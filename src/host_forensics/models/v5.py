"""HoST v5.1 / v5.2 model, top-4 LoRA adapters, Dual-Host-Norm reference, and unified calibration."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mean_valid(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


VISION_ENCODER = "facebook/dinov3-vitl16-pretrain-lvd1689m"
SPEECH_ENCODER = "microsoft/wavlm-large"
ENCODERS = {
    VISION_ENCODER: "ea8dc2863c51be0a264bab82070e3e8836b02d51",
    SPEECH_ENCODER: "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c",
}
VISUAL_ENCODERS = {VISION_ENCODER: ENCODERS[VISION_ENCODER]}
TAP_LAYERS = (6, 12, 18, 24)


def encoder(name):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(name, revision=ENCODERS[name], local_files_only=True)
    if m.config.hidden_size != 1024 or m.config.num_hidden_layers != 24:
        raise ValueError(f"Unexpected encoder configuration for {name}")
    return m.requires_grad_(False).eval()


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper around a frozen nn.Linear (zero-init B)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + delta * self.scale


def _inject_top_lora(root: nn.Module, block_paths: list[str], proj_names: tuple[str, ...], rank: int):
    if rank <= 0:
        return
    for bpath in block_paths:
        mod = root
        for part in bpath.split("."):
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        for pname in proj_names:
            orig = getattr(mod, pname)
            if isinstance(orig, nn.Linear):
                setattr(mod, pname, LoRALinear(orig, rank=rank, alpha=float(2 * rank)))


class Frozen(nn.Module):
    def __init__(self, vision_chunk=256, lora_rank=0, lora_blocks=4, visual_only=False):
        super().__init__()
        self.visual_only = visual_only
        self.vision = encoder(VISION_ENCODER)
        self.speech = None if visual_only else encoder(SPEECH_ENCODER)
        self.vision_chunk = vision_chunk
        self.lora_rank = lora_rank
        if lora_rank > 0:
            v_blocks = [f"model.layer.{i}.attention" for i in range(24 - lora_blocks, 24)]
            _inject_top_lora(self.vision, v_blocks, ("q_proj", "k_proj", "v_proj", "o_proj"), lora_rank)
            if self.speech is not None:
                # WavLM attention reads q/k/v .weight/.bias directly; adapt its FFN layers cleanly instead.
                a_blocks = [f"encoder.layers.{i}.feed_forward" for i in range(24 - lora_blocks, 24)]
                _inject_top_lora(self.speech, a_blocks, ("intermediate_dense", "output_dense"), lora_rank)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, frames, wave=None, mask=None, depth_weights=None, skip_audio=False):
        grad_ctx = torch.enable_grad() if (self.lora_rank > 0 and self.training) else torch.no_grad()
        with grad_ctx:
            b, t = frames.shape[:2]
            feats = []
            x = (frames.flatten(0, 1) - self.mean) / self.std
            w_d = depth_weights.softmax(0) if depth_weights is not None else None
            for chunk in x.split(self.vision_chunk):
                out = self.vision(chunk, output_hidden_states=True)
                taps = []
                for idx in TAP_LAYERS:
                    h = out.last_hidden_state[:, -256:] if idx == 24 else F.layer_norm(
                        out.hidden_states[idx][:, -256:], (1024,))
                    taps.append(h)
                if w_d is not None:
                    # Fuse 4 taps per chunk immediately to cut activation VRAM by 4x.
                    fused = sum(taps[i] * w_d[i] for i in range(len(TAP_LAYERS)))
                    feats.append(fused)
                else:
                    feats.append(torch.stack(taps, 1))
                del out
            vis = (torch.cat(feats).view(b, t, 256, 1024) if w_d is not None
                   else torch.cat(feats).view(b, t, len(TAP_LAYERS), 256, 1024))
            if self.visual_only or self.speech is None or skip_audio:
                return vis, None
            count = mask.sum(-1, keepdim=True).clamp_min(1)
            wav = (wave - (wave * mask).sum(-1, keepdim=True) / count) * mask
            wav = wav / ((wav.square().sum(-1, keepdim=True) / count).sqrt() + 1e-5)
            attn = mask | ~mask.any(-1, keepdim=True)
            aud = self.speech(input_values=wav, attention_mask=attn.long(),
                              output_hidden_states=True).hidden_states
            speech = torch.stack([
                F.adaptive_avg_pool1d(aud[idx].transpose(1, 2), 80).transpose(1, 2)
                for idx in TAP_LAYERS
            ], 1)
            return vis, speech


def _srm_kernels():
    """Three classic zero-DC SRM forensic high-pass filters (5x5)."""
    k1 = torch.tensor([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0],
    ], dtype=torch.float32) / 4.0
    k2 = torch.tensor([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=torch.float32) / 12.0
    k3 = torch.tensor([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -2, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=torch.float32) / 2.0
    return torch.stack([k1, k2, k3], dim=0).unsqueeze(1)


class Mouth(nn.Module):
    """Native-resolution 20 Hz mouth CNN with SRM forensic high-pass filters + RGB + delta."""

    def __init__(self):
        super().__init__()
        self.register_buffer("srm", _srm_kernels())
        self.stem = nn.Sequential(
            nn.Conv2d(9, 32, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.temporal = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(128, 128, 3, padding=d, dilation=d),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(128, 128, 1),
            )
            for d in (1, 2, 4)
        )

    def forward(self, rgb, visible):
        b, t = rgb.shape[:2]
        x = rgb.permute(0, 1, 4, 2, 3).float() / 255.0
        delta = torch.diff(x, dim=1, prepend=x[:, :1])
        delta[:, 1:] *= (visible[:, :-1] & visible[:, 1:])[:, :, None, None, None]
        gray = x.mean(2, keepdim=True).flatten(0, 1)
        srm_res = F.conv2d(gray, self.srm.to(gray.dtype), padding=2).clamp(-1.0, 1.0)
        inp = torch.cat([x, delta * 4.0, srm_res.view(b, t, 3, 112, 112) * 4.0], dim=2)
        z = self.stem(inp.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        z = z.view(b, t, 128).transpose(1, 2)
        vis_f = visible[:, None].to(z.dtype)
        for layer in self.temporal:
            z = z + layer(z * vis_f)
        if t != 80:
            z = F.interpolate(z * vis_f, size=80, mode="linear", align_corners=False)
        else:
            z = z * vis_f
        return z


def masks(track, grid, detected):
    center = track[..., None, :2]
    size = track[..., None, 2:4].clamp_min(12)
    radius = ((grid - center) / size).abs().amax(-1)
    mouth = ((grid - track[..., None, 4:]) / size).abs().amax(-1) < .24
    face = radius <= .52
    ring = (radius > .60) & (radius <= .95)
    scene = radius > .95
    ref = (radius > .60) & detected.unsqueeze(-1)
    region = torch.stack([face, mouth, ring, scene], dim=-2)
    fallback = torch.ones_like(region)
    region = torch.where(detected[..., None, None] & region.any(-1, keepdim=True), region, fallback)
    return region.float() / region.sum(-1, keepdim=True), ref


def median_context(values, ref):
    """Median and log MAD over out-of-face patches, one vector per time."""
    context = values.masked_fill(~ref[..., None], float("nan"))
    med = context.nanmedian(dim=2).values.nan_to_num()
    mad = (context - med[:, :, None]).abs().nanmedian(dim=2).values.nan_to_num()
    return torch.cat([med, (mad + .01).log()], dim=-1)


def lowlevel(rgb):
    # Strictly local features outside trainable ViT to construct reference stability targets.
    x = rgb.flatten(0, 1)
    gray = x.mean(1, keepdim=True)
    high = (gray - F.avg_pool2d(gray, 3, stride=1, padding=1, count_include_pad=False)).abs()
    grad = F.pad((gray[..., 1:] - gray[..., :-1]).abs(), (0, 1))
    return F.avg_pool2d(torch.cat([x, high, grad], 1), 16).view(*rgb.shape[:2], 5, 256).transpose(2, 3)


class Reference(nn.Module):
    def __init__(self, w, mode, dual_host=False):
        super().__init__()
        self.mode = mode
        self.dual_host = dual_host
        self.gate = nn.Sequential(nn.Linear(13, 32), nn.GELU(), nn.Linear(32, 1))
        self.project = nn.Sequential(nn.Linear(1024, w), nn.GELU(), nn.Linear(w, 1024))
        self.out_gain = nn.Parameter(torch.ones(1024))
        if dual_host:
            # Host-centered directional stream (cancels additive domain/codec shifts across corpora).
            self.sem_gate = nn.Parameter(torch.full((1024,), 0.5))
        else:
            self.sem_gate = None
        self.register_buffer("scale", torch.ones(10))
        self.register_buffer("tau", torch.tensor(1.0))

    def forward(self, tokens, region, ref, local):
        h = median_context(local, ref)
        support = ref.sum(-1)
        stats = torch.cat([
            h,
            support[..., None] / 256.0,
            torch.diff(h, dim=1, prepend=h[:, :1]).abs().mean(-1, keepdim=True),
            (median_context(local[:, :, ::2], ref[:, :, ::2]) -
             median_context(local[:, :, 1::2], ref[:, :, 1::2])).abs().mean(-1, keepdim=True),
        ], -1)
        q = self.gate(stats).squeeze(-1).float().sigmoid()
        weight = ref.float() / support.clamp_min(1).unsqueeze(-1)
        pooled = region.to(tokens.dtype) @ tokens
        mu = weight.to(tokens.dtype).unsqueeze(-2) @ tokens
        var = (weight.unsqueeze(-2) @ tokens.float().square()) - mu.float().square()
        std = var.clamp_min(0.01).sqrt()
        centered = pooled[:, :, :2].float() - mu.float()
        z_norm = 10.0 * torch.tanh((centered / std) / 10.0)
        z = self.project(z_norm.to(tokens.dtype)) * self.out_gain.to(tokens.dtype)
        confidence = q if self.mode == "free" else q.detach()
        if self.mode in ("absolute", "constant"):
            confidence = torch.full_like(q, float(self.mode == "constant"))
        has_sup = (support >= 12).to(tokens.dtype)
        z = z * (confidence * has_sup)[..., None, None]
        if self.dual_host and self.sem_gate is not None:
            # Dual-Host-Norm: replace unnormalized raw face tokens with host-centered direction + residual
            # when valid host support exists, falling back cleanly to absolute tokens otherwise.
            sem_centered = F.layer_norm(centered.to(tokens.dtype), (1024,)) * self.sem_gate.to(tokens.dtype)
            face_out = torch.where(
                (support >= 12)[..., None, None],
                sem_centered + z,
                pooled[:, :, :2],
            )
            ring_scene = torch.where(
                (support >= 12)[..., None, None],
                F.layer_norm((pooled[:, :, 2:].float() - mu.float()).to(tokens.dtype), (1024,)) * 0.5,
                pooled[:, :, 2:],
            )
            return torch.cat([face_out, ring_scene], dim=2), q, h
        return torch.cat([pooled[:, :, :2] + z, pooled[:, :, 2:]], dim=2), q, h

    @torch.no_grad()
    def target(self, h):
        d = ((h[0::2] - h[1::2]).abs() / self.scale).mean(-1)
        return torch.exp(-d / self.tau)


class Timeline(nn.Module):
    def __init__(self, cin, width):
        super().__init__()
        self.project = nn.Conv1d(cin, width, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GELU(), nn.Dropout(.1),
            nn.Conv1d(width, width, 1)) for d in (1, 2, 4, 8))
        self.head = nn.Conv1d(width, 3, 1)

    def forward(self, x, valid):
        x = self.project(x)
        vf = valid[:, None].to(x.dtype)
        for block in self.blocks:
            x = x + block(x * vf)
        y = self.head(x).float()
        has_valid = valid.any(1)
        logits = y[:, 0].masked_fill(~valid, -1e4)
        raw_score = (torch.logsumexp(3.0 * logits, 1) - valid.sum(1).clamp_min(1).log()) / 3.0
        score = torch.where(has_valid, raw_score, torch.full_like(raw_score, -1e4))
        return score, logits, F.softplus(y[:, 1:].transpose(1, 2)), has_valid


class HoSTV5(nn.Module):
    def __init__(self, width=256, mode="paired", fast=True, vision_chunk=256,
                 lora_rank=0, dual_host=False, visual_only=False):
        super().__init__()
        self.visual_only = visual_only
        self.frozen = Frozen(vision_chunk=vision_chunk, lora_rank=lora_rank, visual_only=visual_only)
        self.fast = fast
        self.lora_rank = lora_rank
        self.dual_host = dual_host
        self.depth = nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.speech_depth = None if visual_only else nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.ref = Reference(width, mode, dual_host=dual_host)
        self.down = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))

        def attention(layers=2):
            layer = nn.TransformerEncoderLayer(
                width, 4, 2 * width, 0.1, "gelu", batch_first=True, norm_first=True
            )
            return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

        self.space = attention(2)
        self.time = attention(2)
        self.up = nn.Linear(width, 1024)
        self.vis_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 128))
        self.mouth = Mouth()
        self.video = Timeline(640, width)
        self.audio = None if visual_only else Timeline(1024, width)
        axis = torch.arange(16) * 16 + 8
        self.register_buffer("grid", torch.cartesian_prod(axis, axis).flip(-1).float())

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained backbone norms/dropouts in eval mode even when LoRA adapters train.
        self.frozen.vision.eval()
        if self.frozen.speech is not None:
            self.frozen.speech.eval()
        self.frozen.training = mode
        return self

    def trainable_state_dict(self):
        return {
            k: v for k, v in self.state_dict().items()
            if (not k.startswith("frozen.")) or (".lora_" in k)
        }

    def load_trainable_state_dict(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        bad_missing = [k for k in missing if (not k.startswith("frozen.")) or (".lora_" in k)]
        if extra or bad_missing:
            raise ValueError(f"Incompatible trainable checkpoint: extra={extra[:5]}, missing={bad_missing[:5]}")

    def forward(self, batch):
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255.0
        b, t = rgb.shape[:2]
        amask = batch.get("amask")
        skip_audio = (
            self.visual_only
            or self.audio is None
            or (not self.training and (amask is None or not bool(amask.any().item())))
        )
        z, speech = self.frozen(rgb, batch.get("audio"), amask, depth_weights=self.depth, skip_audio=skip_audio)
        idx = torch.linspace(0, batch["valid"].shape[1] - 1, t, device=z.device).round().long()
        context_mask = batch["valid"][:, idx]
        regions, ref = masks(batch["track"], self.grid, batch["visible"][:, idx])
        absolute, q, h = self.ref(z, regions, ref, lowlevel(rgb))
        s = self.space(self.down(absolute).reshape(b * t, 4, -1)).view(b, t, 4, -1)
        sequence = s.transpose(1, 2).reshape(b * 4, t, -1)
        pad = ~context_mask
        pad = pad & ~pad.all(1, keepdim=True)
        update = self.time(sequence, src_key_padding_mask=pad.repeat_interleave(4, 0))
        full = absolute + self.up(update.view(b, 4, t, -1).transpose(1, 2))
        low = self.vis_proj(full).flatten(2).transpose(1, 2)
        low = F.interpolate(low * context_mask[:, None].to(low.dtype), size=80,
                            mode="linear", align_corners=False)
        if self.fast:
            fast = self.mouth(batch["mouth"], batch["visible"])
        else:
            fast = low.new_zeros((b, 128, 80))
        if batch["valid"].shape[1] == 80:
            vm = batch["valid"].bool()
        else:
            vm = F.interpolate(batch["valid"][:, None].float(), size=80, mode="nearest")[:, 0].bool()
        video = self.video(torch.cat([low, fast], 1), vm)
        if skip_audio:
            am = torch.zeros_like(vm)
            audio = (
                video[0].new_full(video[0].shape, -1e4),
                video[1].new_full(video[1].shape, -1e4),
                video[2].new_zeros(video[2].shape),
                torch.zeros_like(video[3]),
            )
        else:
            a = (speech * self.speech_depth.softmax(0).view(1, -1, 1, 1)).sum(1)
            am = batch["amask"].view(b, 80, 800).any(-1)
            audio = self.audio(a.transpose(1, 2), am)
        return dict(
            score=torch.stack([video[0], audio[0]], 1),
            logits=torch.stack([video[1], audio[1]], 1),
            bounds=torch.stack([video[2], audio[2]], 1),
            valid=torch.stack([vm, am], 1),
            has_valid=torch.stack([video[3], audio[3]], 1),
            q=q,
            h=h,
            support=(ref.sum(-1) >= 12) & context_mask,
        )


def objective(out, batch, ref, rank_weight, pol_weight=0.35):
    scores, labels = out["score"], batch["labels"]
    has_valid = out["has_valid"]
    y = labels.clamp_min(0)
    track = mean_valid(
        F.binary_cross_entropy_with_logits(scores, y, reduction="none"),
        (labels >= 0) & has_valid,
    )
    changed = (labels[0::2] == 0) & (labels[1::2] == 1) & has_valid[0::2] & has_valid[1::2]
    rank = mean_valid(F.relu(1.0 + scores[0::2] - scores[1::2]), changed)

    # Balanced focal loss ONLY on clips with explicit temporal targets (event >= 0).
    known = (batch["event"] >= 0) & out["valid"]
    gt = batch["event"].clamp_min(0)
    ce = F.binary_cross_entropy_with_logits(out["logits"], gt, reduction="none")
    pt = torch.exp(-ce)
    alpha_t = 0.75 * gt + 0.25 * (1.0 - gt)
    event = mean_valid(alpha_t * (1.0 - pt).square() * ce, known)

    x, target = out["bounds"], batch["bounds"]
    overlap = torch.minimum(x, target).sum(-1)
    union = torch.maximum(x, target).sum(-1).clamp_min(1e-5)
    centers = (x[..., 1] - x[..., 0] - target[..., 1] + target[..., 0]) / 2.0
    diou = mean_valid(1.0 - overlap / union + (centers / union).square(), known & (gt > 0))

    # Cross-domain genuine de-polarization + upper-tail clamp (reduces OOD genuine FAR).
    pol_terms = []
    for k in range(2):
        clean_k = (labels[:, k] == 0) & has_valid[:, k]
        if clean_k.sum() >= 2:
            sc = scores[clean_k, k]
            var_k = sc.var(unbiased=False)
            tail_k = F.relu(sc - sc.mean().detach() - 1.5).square().mean()
            pol_terms.append(var_k + 0.5 * tail_k)
    pol = torch.stack(pol_terms).mean() if pol_terms else scores.new_zeros(())

    # Supervise reference reliability on BOTH views of aligned pairs.
    support = out["support"][0::2] & out["support"][1::2]
    drift = (batch["track"][::2, :, :2] - batch["track"][1::2, :, :2]).norm(dim=-1)
    ref_mask = support & (drift < 16.0)
    qstar = ref.target(out["h"])
    ref_edit = mean_valid(F.smooth_l1_loss(out["q"][1::2], qstar, reduction="none", beta=0.1), ref_mask)
    ref_orig = mean_valid(F.smooth_l1_loss(out["q"][0::2], qstar, reduction="none", beta=0.1), ref_mask)
    reference = 0.5 * (ref_edit + ref_orig)

    loss = track + 0.5 * (event + diou) + rank_weight * rank + pol_weight * pol
    if ref.mode == "paired":
        loss = loss + 0.1 * reference
    return loss, torch.stack([track, event, diou, rank, reference, pol]).detach()


# ---------------------------------------------------------------------------
# Unified Conformal Calibration & Decision Rule (shared by train, eval, predict)
# ---------------------------------------------------------------------------

def conformal_quantile(values, target_far=0.05):
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    k = math.ceil((len(ordered) + 1) * (1.0 - target_far))
    if k > len(ordered):
        raise ValueError(f"Not enough verified genuine sources to calibrate (n={len(ordered)})")
    return float(ordered[k - 1])


def fit_calibration(scores, has_valid, vis_labels, aud_labels=None, target_far=0.05,
                    spread_floor=0.25, visual_only=False):
    """Fit verified-only per-track conformal cutoffs plus a symmetric joint AV shift.

    When visual_only=True, calibrates strictly on verified genuine visual tracks without
    requiring audio labels or audio streams. Otherwise strictly excludes unverified tracks
    (e.g., TalkLip audio == -1) from audio/AV calibration.
    """
    scores = np.asarray(scores, dtype=np.float64)
    has_valid = np.asarray(has_valid, dtype=bool)
    vis_labels = np.asarray(vis_labels)

    vis_ok = (vis_labels == 0) & has_valid[:, 0]
    if visual_only:
        if vis_ok.sum() < 20:
            raise ValueError(f"Insufficient verified genuine visual calibration clips: vis={int(vis_ok.sum())}")
        vis_center = float(scores[vis_ok, 0].mean())
        vis_spread = max(float(scores[vis_ok, 0].std()), spread_floor)
        z_vis = (scores[vis_ok, 0] - vis_center) / vis_spread
        visual_q = conformal_quantile(z_vis, target_far)
        return dict(
            schema="v5.3_visual_only",
            visual_only=True,
            center=[vis_center, 0.0],
            spread=[vis_spread, 1.0],
            visual=visual_q,
            audio=0.0,
            delta_av=0.0,
            visual_av=visual_q,
            audio_av=0.0,
            n_visual=int(vis_ok.sum()),
            n_audio=0,
            n_av=0,
            target_far=float(target_far),
        )

    aud_labels = np.asarray(aud_labels)
    aud_ok = (aud_labels == 0) & has_valid[:, 1]
    av_ok = vis_ok & aud_ok

    if vis_ok.sum() < 20 or aud_ok.sum() < 20 or av_ok.sum() < 20:
        raise ValueError(
            f"Insufficient verified genuine calibration clips: "
            f"vis={int(vis_ok.sum())}, aud={int(aud_ok.sum())}, av={int(av_ok.sum())}"
        )

    center = np.array([scores[vis_ok, 0].mean(), scores[aud_ok, 1].mean()], dtype=np.float64)
    spread = np.array([
        max(float(scores[vis_ok, 0].std()), spread_floor),
        max(float(scores[aud_ok, 1].std()), spread_floor),
    ], dtype=np.float64)
    z = (scores - center) / spread

    visual_q = conformal_quantile(z[vis_ok, 0], target_far)
    audio_q = conformal_quantile(z[aud_ok, 1], target_far)

    # Centered per-track margins: > 0 exceeds marginal 5% FAR on that track.
    m_v = z[:, 0] - visual_q
    m_a = z[:, 1] - audio_q
    # Joint conformal shift delta_av ensures P(max(m_v, m_a) > delta_av | RR) <= target_far
    # while keeping BOTH tracks on symmetric scales.
    delta_av = conformal_quantile(np.maximum(m_v[av_ok], m_a[av_ok]), target_far)

    return dict(
        schema="v5.2_unified_margin",
        center=center.tolist(),
        spread=spread.tolist(),
        visual=visual_q,
        audio=audio_q,
        delta_av=delta_av,
        # Effective per-track thresholds in z-space for AV mode:
        visual_av=visual_q + delta_av,
        audio_av=audio_q + delta_av,
        n_visual=int(vis_ok.sum()),
        n_audio=int(aud_ok.sum()),
        n_av=int(av_ok.sum()),
        target_far=float(target_far),
    )


def decide_tracks(scores, has_valid, cal):
    """Unified decision rule shared identically across train, eval, and predict.

    Args:
        scores: (..., 2) raw visual & audio track logits
        has_valid: (..., 2) boolean stream validity flags
        cal: calibration dict from fit_calibration() (also supports legacy v5.1 schema)
    Returns:
        dict with z, margin, joint_margin, visual_flag, audio_flag, overall_flag, threshold_used
    """
    scores = np.asarray(scores, dtype=np.float64)
    has_valid = np.asarray(has_valid, dtype=bool)
    single = scores.ndim == 1
    if single:
        scores = scores[None, :]
        has_valid = has_valid[None, :]

    center = np.asarray(cal["center"], dtype=np.float64)
    spread = np.asarray(cal["spread"], dtype=np.float64)
    z = (scores - center) / spread

    vis_q = float(cal["visual"])
    aud_q = float(cal["audio"])
    delta_av = float(cal.get("delta_av", 0.0))

    # Margin relative to each track's marginal 5% FAR cutoff
    m_v = z[:, 0] - vis_q
    m_a = z[:, 1] - aud_q
    has_v = has_valid[:, 0]
    has_a = has_valid[:, 1]

    # Silent clips use threshold 0.0 (marginal 5% visual FAR); AV clips use delta_av (joint 5% FAR).
    thresh = np.where(has_a, delta_av, 0.0)
    vis_flag = has_v & (m_v > thresh)
    aud_flag = has_a & (m_a > delta_av)
    joint_margin = np.where(has_a, np.maximum(m_v, m_a), m_v)
    overall_flag = vis_flag | aud_flag

    out = dict(
        z=z[0] if single else z,
        margin=np.stack([m_v, m_a], -1)[0] if single else np.stack([m_v, m_a], -1),
        joint_margin=float(joint_margin[0]) if single else joint_margin,
        threshold=float(thresh[0]) if single else thresh,
        visual_flag=bool(vis_flag[0]) if single else vis_flag,
        audio_flag=bool(aud_flag[0]) if single else aud_flag,
        overall_flag=bool(overall_flag[0]) if single else overall_flag,
    )
    return out
