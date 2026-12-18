"""Fixed recording-level scoring contract. Adapters see media, never benchmark labels."""
from dataclasses import is_dataclass
import math

import numpy as np
import torch

from host_forensics import config
from host_forensics.models.host_model import HoSTForensicsModel

from .policy import decide


def starts(length):
    end = max(0., length - 4.)
    return [*np.arange(0., end, 2.).tolist(), end]


def suppress(proposals, limit=5):
    kept = []
    for logit, a, b, peak in sorted(proposals, reverse=True):
        if any(max(0., min(b, x["end"]) - max(a, x["start"])) >
               .5 * (max(b, x["end"]) - min(a, x["start"])) for x in kept):
            continue
        kept.append(dict(start=round(a, 3), end=round(b, 3), peak=round(peak, 3),
                         event_logit=round(logit, 4)))
        if len(kept) == limit:
            break
    return kept


class Detector:
    @torch.inference_mode()
    def score(self, path, length, mode):
        scores = [None, None]
        events = [[], []]
        covered = valid = 0
        windows = starts(length)
        for start in windows:
            values, proposals, coverage = self.window(str(path), start, length, mode)
            for i, s in enumerate(values):
                if s is None:
                    continue
                if not math.isfinite(s):
                    raise ValueError(f"Invalid window score at {start}")
                scores[i] = s if scores[i] is None else max(scores[i], s)
                events[i].extend(proposals[i])
            if coverage:
                covered += coverage[0]
                valid += coverage[1]
        if scores[0] is None or (mode == "av" and scores[1] is None):
            raise ValueError(f"Missing required track in {path}")
        return dict(scores=scores, proposals=[suppress(p) for p in events], windows=len(windows),
                    mouth_tracking_coverage=covered / valid if valid else None)

    def predict(self, path, mode="auto", policies=None):
        from host_forensics.data.v5 import duration
        length = duration(str(path))
        raw = self.score(path, round(length, 6), mode)
        key = "av" if raw["scores"][1] is not None else "visual"
        choice = decide(raw["scores"], policies[key] if policies else self.policy)
        tracks = {}
        for i, name in enumerate(("visual", "audio")):
            flag = choice["flags"][i]
            tracks[name] = None if choice["z"][i] is None else dict(
                flagged=flag, standardized_score=choice["z"][i], margin=choice["track_margins"][i],
                evidence_seconds=raw["proposals"][i] if flag else [])
        return dict(duration_seconds=length, flagged=choice["flagged"], margin_threshold=choice["threshold"],
                    joint_margin=choice["joint"],
                    tracks=tracks, mouth_tracking_coverage=raw["mouth_tracking_coverage"],
                    checkpoint_step=self.step)


class V5(Detector):
    audio = True

    def __init__(self, saved, device):
        from host_forensics.models.v5 import ENCODERS, VISUAL_ENCODERS, HoSTV5
        cfg = saved["config"]
        visual_only = bool(cfg.get("visual_only", False))
        expected_encoders = VISUAL_ENCODERS if visual_only else ENCODERS
        if cfg.get("version") not in ("5.1", "5.2", "5.3") or cfg.get("encoders") != expected_encoders:
            raise ValueError("This adapter requires v5.1/5.2/5.3 and its pinned encoders. Export other versions separately.")
        self.audio = not visual_only
        self.step = saved["step"]
        self.policy = saved["calibration"]
        self.device = device
        self.model = HoSTV5(
            cfg["width"], cfg["mode"], not cfg["no_mouth"],
            lora_rank=cfg.get("lora_rank", 0), dual_host=cfg.get("dual_host", False),
            visual_only=visual_only,
        )
        self.model.load_trainable_state_dict(saved["model"])
        self.model.to(device).eval()
        torch.backends.mha.set_fastpath_enabled(False)

    def inputs(self, path, start, visual_only=False):
        from host_forensics.data.v5 import View, sample
        return sample(View(path, -1, -1), start, visual_only=(not self.audio) or visual_only)

    def window(self, path, start, length, mode):
        item = self.inputs(path, start, visual_only=(mode == "visual"))
        if mode == "visual":
            item["amask"].fill(False)
            item["audio"].fill(0)
        batch = {k: torch.as_tensor(v).unsqueeze(0).to(self.device) for k, v in item.items()}
        out = self.model(batch)  # Match FP32 single-recording inference.
        values, events = [None, None], [[], []]
        for k, present in enumerate(out["valid"][0].any(-1).tolist()):
            if not present:
                continue
            values[k] = out["score"][0, k].item()
            logits = out["logits"][0, k].float().cpu().numpy()
            valid = out["valid"][0, k].cpu().numpy()
            offsets = out["bounds"][0, k].float().cpu().numpy()
            for i in np.argsort(-logits)[:12]:
                t = start + (int(i) + .5) / 20
                if valid[i] and t < length:
                    lo, hi = offsets[i].tolist()
                    a, b = max(start, t - lo), min(start + 4, length, t + hi)
                    if b > a:
                        events[k].append((float(logits[i]), a, b, t))
        return values, events, (int(item["visible"].sum()), int(item["valid"].sum()))


class V50(V5):
    def __init__(self, saved, device):
        from . import v50
        cfg = saved["config"]
        if cfg.get("code_sha256") != v50.CODE or cfg.get("encoders") != v50.ENCODERS:
            raise ValueError("Unknown v5.0 implementation or encoder revision")
        self.step = saved["step"]
        self.policy = saved["calibration"]
        self.device = device
        self.model = v50.HoSTV5(cfg["width"], cfg["mode"], not cfg["no_mouth"])
        expected = {k for k in self.model.state_dict() if not k.startswith("frozen.")}
        if saved["model"].keys() != expected:
            raise ValueError("Unexpected v5.0 trainable state")
        self.model.load_state_dict(saved["model"], strict=False)
        self.model.to(device).eval()
        torch.backends.mha.set_fastpath_enabled(False)

    def inputs(self, path, start, visual_only=False):
        from .v50 import inputs
        return inputs(path, start, visual_only=visual_only)


class SilentPrior(torch.nn.Module):
    """Original no-KP and visual-only LAV-DF ablation from run_lavdf_av_benchmark."""

    def __init__(self, verifier):
        super().__init__()
        self.silent_prior = verifier.silent_prior
        self.norm = verifier.norm

    def forward(self, visual_tokens, anchor_probs, audio_tokens, has_audio):
        b, t = visual_tokens.shape[:2]
        return self.norm(self.silent_prior.expand(b, t, -1).to(dtype=visual_tokens.dtype))


class Legacy(Detector):
    """HoST-MoE checkpoint with embedded configuration, using CLI center-crop inputs."""
    step = None

    def __init__(self, saved, device):
        from host_forensics.data.video_io import extract_video_and_audio_ffmpeg
        self.decode = extract_video_and_audio_ffmpeg
        self.cfg = saved["config"]
        self.device = device
        self.audio = bool(self.cfg.backbone.audio_name)
        state = saved["model_state_dict"]
        # Before Dual-Host-Norm the non-strict branch used FiLM. Pickled
        # dataclasses would otherwise inherit the newer True class default.
        if "dual_host_norm" not in vars(self.cfg.shdc):
            self.cfg.shdc.dual_host_norm = False
        self.model = HoSTForensicsModel(self.cfg)
        if {k for k in state if k.startswith("kp_verifier.")} == {
            "kp_verifier.silent_prior", "kp_verifier.norm.weight", "kp_verifier.norm.bias"
        }:
            self.model.kp_verifier = SilentPrior(self.model.kp_verifier)
        self.model.load_state_dict(state, strict=True)
        c = self.model.calibrator
        if not bool(c.is_calibrated):
            raise ValueError("Expected calibrated legacy checkpoint")
        self.policy = dict(center=[float(c.visual_thresh), float(c.audio_thresh)],
                           spread=[float(c.visual_scale), float(c.audio_scale)], visual=0., av=0.)
        self.model.to(device).eval()

    def window(self, path, start, length, mode):
        skip_audio = (mode == "visual") or (not self.audio)
        x = self.decode(path, self.cfg.train.num_frames, self.cfg.backbone.img_size,
                        self.cfg.backbone.sample_rate, max_duration_sec=4., start_sec=start,
                        skip_audio=skip_audio)
        present = (not skip_audio) and x["has_audio"]
        audio = x["audio"][None].to(self.device) if present else None
        with self.model._inference_amp_context(self.device):
            out = self.model(x["video"][None].to(self.device), audio=audio, duration_sec=x["duration_sec"])
        scores = [out.visual_track_logit.item(), out.audio_track_logit.item() if present else None]
        events = [[], []]
        for k, pyramid in enumerate((out.visual_pyramid, out.audio_pyramid)):
            if pyramid is not None and scores[k] is not None:
                for p in pyramid["proposals"][0]:
                    a, b = max(start, start + p.start_sec), min(length, start + p.end_sec)
                    if b > a:
                        events[k].append((float(p.score), float(a), float(b), float((a+b)/2)))
        return scores, events, None


class V6(Detector):
    audio = False

    def __init__(self, saved, device):
        from host_forensics.models.v6 import VISUAL_ENCODERS, HoSTV6
        cfg = saved["config"]
        if not str(cfg.get("version", "")).startswith("6.") or cfg.get("encoders") != VISUAL_ENCODERS:
            raise ValueError("This adapter requires HoST v6.x with its pinned visual encoder.")
        self.step = saved["step"]
        self.policy = saved["calibration"]
        self.device = device
        self.model = HoSTV6(
            width=cfg["width"],
            mode=cfg["mode"],
            fast=not cfg.get("no_mouth", False),
            vision_chunk=cfg.get("vision_chunk", 128),
            lora_rank=cfg.get("lora_rank", 8),
            lora_blocks=cfg.get("lora_blocks", 6),
            principal_rank=cfg.get("principal_rank", 64),
        )
        self.model.load_trainable_state_dict(saved["model"])
        self.model.to(device).eval()
        torch.backends.mha.set_fastpath_enabled(False)

    def window(self, path, start, length, mode):
        from host_forensics.data.v6 import View, sample
        item = sample(View(path, -1, -1), start)
        batch = {k: torch.as_tensor(v).unsqueeze(0).to(self.device) for k, v in item.items()}
        out = self.model(batch)
        values, events = [None, None], [[], []]
        if bool(out["has_valid"][0, 0].item()):
            values[0] = out["score"][0, 0].item()
            logits = out["logits"][0, 0].float().cpu().numpy()
            valid = out["valid"][0, 0].cpu().numpy()
            offsets = out["bounds"][0, 0].float().cpu().numpy()
            for i in np.argsort(-logits)[:12]:
                t = start + (int(i) + 0.5) / 20.0
                if valid[i] and t < length:
                    lo, hi = offsets[i].tolist()
                    a, b = max(start, t - lo), min(start + 4.0, length, t + hi)
                    if b > a:
                        events[0].append((float(logits[i]), a, b, t))
        return values, events, (int(item["visible"].sum()), int(item["valid"].sum()))


class V65(Detector):
    audio = False

    def __init__(self, saved, device):
        from host_forensics.models.v65 import VISUAL_ENCODERS, HoSTV65
        cfg = saved["config"]
        if not str(cfg.get("version", "")).startswith("6.5") or cfg.get("encoders") != VISUAL_ENCODERS:
            raise ValueError("This adapter requires HoST v6.5 with its pinned visual encoder.")
        self.step = saved["step"]
        self.policy = saved["calibration"]
        self.length_gamma = float(self.policy.get("length_gamma", 0.0))
        self.device = device
        self.model = HoSTV65(
            width=cfg["width"],
            mode=cfg["mode"],
            fast=not cfg.get("no_mouth", False),
            ctx_size=cfg.get("ctx_size", 320),
            vision_chunk=cfg.get("vision_chunk", 64),
            lora_rank=cfg.get("lora_rank", 8),
            lora_blocks=cfg.get("lora_blocks", 8),
            principal_rank=cfg.get("principal_rank", 512),
            dino_drop_prob=0.0,
            sem_drop_prob=0.0,
        )
        self.model.load_trainable_state_dict(saved["model"])
        self.model.to(device).eval()
        torch.backends.mha.set_fastpath_enabled(False)

    @torch.inference_mode()
    def score(self, path, length, mode):
        res = super().score(path, length, mode)
        if self.length_gamma > 0.0 and res["scores"][0] is not None:
            res["scores"][0] = float(res["scores"][0]) - self.length_gamma * math.log(max(1, int(res["windows"])))
        return res

    def window(self, path, start, length, mode):
        from host_forensics.data.v65 import View, sample
        item = sample(View(path, -1, -1), start)
        batch = {k: torch.as_tensor(v).unsqueeze(0).to(self.device) for k, v in item.items()}
        out = self.model(batch)
        values, events = [None, None], [[], []]
        if bool(out["has_valid"][0, 0].item()):
            values[0] = out["score"][0, 0].item()
            logits = out["logits"][0, 0].float().cpu().numpy()
            valid = out["valid"][0, 0].cpu().numpy()
            offsets = out["bounds"][0, 0].float().cpu().numpy()
            for i in np.argsort(-logits)[:12]:
                t = start + (int(i) + 0.5) / 20.0
                if valid[i] and t < length:
                    lo, hi = offsets[i].tolist()
                    a, b = max(start, t - lo), min(start + 4.0, length, t + hi)
                    if b > a:
                        events[0].append((float(logits[i]), a, b, t))
        return values, events, (int(item["visible"].sum()), int(item["valid"].sum()))


class V66(Detector):
    audio = False

    def __init__(self, saved, device):
        from host_forensics.models.v66 import VISUAL_ENCODERS, HoSTV66
        cfg = saved["config"]
        if not str(cfg.get("version", "")).startswith("6.6") or cfg.get("encoders") != VISUAL_ENCODERS:
            raise ValueError("This adapter requires HoST v6.6 with its pinned visual encoder.")
        self.step = saved["step"]
        self.policy = saved["calibration"]
        self.length_gamma = float(self.policy.get("length_gamma", 0.0))
        self.device = device
        self.model = HoSTV66(
            width=cfg["width"],
            fast=not cfg.get("no_mouth", False),
            ctx_size=cfg.get("ctx_size", 320),
            vision_chunk=cfg.get("vision_chunk", 32),
            tune_ln=not cfg.get("freeze_ln", False),
            grad_checkpointing=False,
            dino_drop_prob=0.0,
            sem_drop_prob=0.0,
            fuse_tau=float(cfg.get("fuse_tau", 1.5)),
        )
        self.model.load_trainable_state_dict(saved["model"])
        self.model.to(device).eval()
        torch.backends.mha.set_fastpath_enabled(False)

    @torch.inference_mode()
    def score(self, path, length, mode):
        from host_forensics.data.v66 import decode_recording_windows_v66
        win_starts = starts(length)
        decoded = decode_recording_windows_v66(str(path), length, window_starts=win_starts)
        scores = [None, None]
        events = [[], []]
        covered = valid_tot = 0
        for start, item in decoded:
            batch = {k: torch.as_tensor(v).unsqueeze(0).to(self.device) for k, v in item.items()}
            out = self.model(batch)
            if bool(out["has_valid"][0, 0].item()):
                s = float(out["score"][0, 0].item())
                if not math.isfinite(s):
                    raise ValueError(f"Invalid window score at {start}")
                scores[0] = s if scores[0] is None else max(scores[0], s)
                logits = out["logits"][0, 0].float().cpu().numpy()
                valid = out["valid"][0, 0].cpu().numpy()
                offsets = out["bounds"][0, 0].float().cpu().numpy()
                for i in np.argsort(-logits)[:12]:
                    t = start + (int(i) + 0.5) / 20.0
                    if valid[i] and t < length:
                        lo, hi = offsets[i].tolist()
                        a, b = max(start, t - lo), min(start + 4.0, length, t + hi)
                        if b > a:
                            events[0].append((float(logits[i]), a, b, t))
            covered += int(item["visible"].sum())
            valid_tot += int(item["valid"].sum())
        if scores[0] is None:
            raise ValueError(f"Missing required visual track in {path}")
        if self.length_gamma > 0.0:
            scores[0] = float(scores[0]) - self.length_gamma * math.log(max(1, len(win_starts)))
        return dict(
            scores=scores,
            proposals=[suppress(p) for p in events],
            windows=len(win_starts),
            mouth_tracking_coverage=covered / valid_tot if valid_tot else None,
        )


class V7o(Detector):
    audio = False

    def __init__(self, saved, device):
        from host_forensics.models.v7o import VISUAL_ENCODERS, OmniHostV7o
        cfg = saved["config"]
        if not str(cfg.get("version", "")).startswith("7o") or cfg.get("encoders") != VISUAL_ENCODERS:
            raise ValueError("This adapter requires HoST v7o (OmniHost) with its pinned visual encoder.")
        self.step = saved["step"]
        self.policy = saved["calibration"]
        self.length_gamma = float(self.policy.get("length_gamma", 0.0))
        self.device = device
        self.model = OmniHostV7o(
            width=cfg.get("width", 256),
            img_size=cfg.get("img_size", 320),
            vision_chunk=max(96, int(cfg.get("vision_chunk", 48))),
            lora_rank=cfg.get("lora_rank", 8),
            lora_start_block=cfg.get("lora_start_block", 4),
            principal_rank=cfg.get("principal_rank", 256),
            tune_layernorm=cfg.get("tune_layernorm", True),
            grad_checkpoint=False,
        )
        self.model.load_trainable_state_dict(saved["model"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def score(self, path, length, mode):
        from host_forensics.data.v7o import sample_inference_windows
        from host_forensics.models.v7o import extract_spatial_regions, soft_nms_1d

        win_starts = starts(length)
        pairs = sample_inference_windows(str(path), win_starts)
        scores = [None, None]
        events = [[], []]
        spatial_regions = []

        use_bf16 = (self.device.type == "cuda")
        bs = 8
        for lo in range(0, len(pairs), bs):
            chunk = pairs[lo:lo + bs]
            views = [v for _, v in chunk]
            batch = {k: torch.as_tensor(np.stack([v[k] for v in views])).to(self.device, non_blocking=True) for k in views[0]}
            with torch.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                out = self.model(batch)
            scores_np = out["score"].float().cpu().numpy()
            hv_np = out["has_valid"].cpu().numpy()
            logits_np = out["pyr_logits"].float().cpu().numpy()
            bounds_np = out["pyr_bounds"].float().cpu().numpy()
            valid_np = out["pyr_valid"].cpu().numpy()
            centers_np = out["pyr_centers"].float().cpu().numpy()
            masks_np = out["mask_logits"].float().cpu().numpy()

            for vi, (st, view) in enumerate(chunk):
                if not bool(hv_np[vi]):
                    continue
                sc = float(scores_np[vi])
                if not math.isfinite(sc):
                    raise ValueError(f"Invalid window score at {st}")
                scores[0] = sc if scores[0] is None else max(scores[0], sc)
                lg = logits_np[vi]
                vl = valid_np[vi]
                offs = bounds_np[vi]
                for ai in np.argsort(-lg)[:16]:
                    if not vl[ai]:
                        continue
                    t = st + float(centers_np[ai])
                    if t >= length:
                        continue
                    dlo, dhi = offs[ai].tolist()
                    a, b = max(st, t - dlo), min(st + 4.0, length, t + dhi)
                    if b > a:
                        events[0].append((float(lg[ai]), a, b, t))
                spatial_regions.extend(
                    extract_spatial_regions(
                        masks_np[vi], view["valid_t"], view["valid_sp"], view["crop_box"], st, prob_thresh=0.50
                    )
                )

        if scores[0] is None:
            raise ValueError(f"Missing required visual track in {path}")
        if self.length_gamma > 0.0:
            scores[0] = float(scores[0]) - self.length_gamma * math.log(max(1, len(win_starts)))
        spatial_regions = sorted(spatial_regions, key=lambda r: -r["peak_prob"])[:8]
        return dict(
            scores=scores,
            proposals=[soft_nms_1d(events[0], limit=5), []],
            windows=len(win_starts),
            mouth_tracking_coverage=None,
            spatial_regions=spatial_regions,
        )

    def predict(self, path, mode="auto", policies=None):
        from host_forensics.data.v7o import duration
        length = duration(str(path))
        raw = self.score(path, round(length, 6), mode)
        choice = decide(raw["scores"], policies["visual"] if policies else self.policy)
        flag = choice["flags"][0]
        tracks = dict(
            visual=dict(
                flagged=flag,
                standardized_score=choice["z"][0],
                margin=choice["track_margins"][0],
                evidence_seconds=raw["proposals"][0] if flag else [],
                flagged_regions=raw["spatial_regions"] if flag else [],
            ),
            audio=None,
        )
        return dict(
            duration_seconds=length,
            flagged=choice["flagged"],
            margin_threshold=choice["threshold"],
            joint_margin=choice["joint"],
            tracks=tracks,
            mouth_tracking_coverage=None,
            checkpoint_step=self.step,
        )


def load_model(path, device):
    with torch.serialization.safe_globals([c for c in vars(config).values() if is_dataclass(c)]):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(saved.get("config"), config.HoSTConfig):
        cls = Legacy
    else:
        ver = str(saved["config"].get("version", ""))
        if ver.startswith("7o"):
            cls = V7o
        elif ver.startswith("6.6"):
            cls = V66
        elif ver.startswith("6.5"):
            cls = V65
        elif ver.startswith("6."):
            cls = V6
        else:
            cls = V5 if "version" in saved["config"] else V50
    return cls(saved, torch.device(device))
