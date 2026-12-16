"""Archived v5.0 inference from Git blobs 32b2cf9 (model) and 80e5055 (sampling).

Trainer c4f3b99 + sampler + model reproduce the fingerprint in both v5.0 exports.
Keep this separate from v5.1's different crop, masks, network and confidence head.
Only inference inputs are needed. Decode fresh so muting never changes a cached wave.
"""
import threading
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CODE = "09756ce6b243665d97c9eab8472074dcfcd16e41cd35ce4de8682d1a436a4fb2"
ROOT = Path("data/v5")
LOCAL = threading.local()
cv2.setNumThreads(1)


ENCODERS = {
    "facebook/dinov3-vitl16-pretrain-lvd1689m": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
    "microsoft/wavlm-large": "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c",
}


def encoder(name):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(name, revision=ENCODERS[name], local_files_only=True)
    if m.config.hidden_size != 1024 or m.config.num_hidden_layers != 24:
        raise ValueError(f"Unexpected encoder configuration for {name}")
    return m.requires_grad_(False).eval()


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = encoder("facebook/dinov3-vitl16-pretrain-lvd1689m")
        self.speech = encoder("microsoft/wavlm-large")
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    @torch.no_grad()
    def forward(self, frames, wave, mask, skip_audio=False):
        b, t = frames.shape[:2]
        feats = []
        x = (frames.flatten(0, 1) - self.mean) / self.std
        for chunk in x.split(64):
            out = self.vision(chunk, output_hidden_states=True)
            mid = F.layer_norm(out.hidden_states[12][:, -256:], (1024,))
            feats.append(torch.stack([mid, out.last_hidden_state[:, -256:]], 1))
            del out
        vis = torch.cat(feats).view(b, t, 2, 256, 1024)
        if skip_audio:
            return vis, None
        count = mask.sum(-1, keepdim=True).clamp_min(1)
        wav = (wave - (wave * mask).sum(-1, keepdim=True) / count) * mask
        wav = wav / ((wav.square().sum(-1, keepdim=True) / count).sqrt() + 1e-5)
        # Supply a nonempty internal mask for silent or missing streams, then
        # exclude their logits and all loss terms using the original valid mask.
        attn = mask | ~mask.any(-1, keepdim=True)
        aud = self.speech(input_values=wav, attention_mask=attn.long(),
                          output_hidden_states=True).hidden_states
        speech = torch.stack([F.adaptive_avg_pool1d(h.transpose(1, 2), 80).transpose(1, 2)
                              for h in (aud[12], aud[-1])], 1)
        return vis, speech


class Mouth(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, (cin, cout) in enumerate(((7, 32), (32, 64), (64, 128))):
            layers.extend([nn.Conv2d(cin, cout, 5 if i == 0 else 3,
                                     stride=4 if i == 0 else 2, padding=2 if i == 0 else 1),
                           nn.GroupNorm(8, cout), nn.GELU()])
        self.spatial = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.temporal = nn.ModuleList(nn.Conv1d(128, 128, 3, padding=d, dilation=d)
                                      for d in (1, 2, 4))

    def forward(self, rgb, visible):
        b, t = rgb.shape[:2]
        x = rgb.permute(0, 1, 4, 2, 3).float() / 255
        delta = torch.diff(x, dim=1, prepend=x[:, :1])
        delta[:, 1:] *= visible[:, :-1, None, None, None]
        gray = x.mean(2, keepdim=True).flatten(0, 1)
        noise = gray - F.avg_pool2d(gray, 3, 1, 1, count_include_pad=False)
        inp = torch.cat([x, delta * 4, noise.view(b, t, 1, 112, 112) * 8], 2)
        z = self.spatial(inp.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        z = z.view(b, t, 128).transpose(1, 2)
        for layer in self.temporal:
            z = z + F.gelu(layer(z * visible[:, None]))
        return F.interpolate(z * visible[:, None], size=80, mode="linear", align_corners=False)


def masks(track, grid, detected):
    center = track[..., None, :2]
    size = track[..., None, 2:4].clamp_min(12)
    radius = ((grid - center) / size).abs().amax(-1)
    mouth = ((grid - track[..., None, 4:]) / size).abs().amax(-1) < .23
    face = radius <= .5
    ring = (radius > .6) & (radius <= .95)
    scene = radius > .95
    ref = (radius > .6) & detected.unsqueeze(-1)
    # Keep separate candidate, mouth, ring and scene tokens, even on tracking failure.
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
    # Deliberately local features. The teacher never sees contextual ViT tokens.
    x = rgb.flatten(0, 1)
    gray = x.mean(1, keepdim=True)
    high = (gray - F.avg_pool2d(gray, 3, stride=1, padding=1, count_include_pad=False)).abs()
    grad = F.pad((gray[..., 1:] - gray[..., :-1]).abs(), (0, 1))
    return F.avg_pool2d(torch.cat([x, high, grad], 1), 16).view(*rgb.shape[:2], 5, 256).transpose(2, 3)


class Reference(nn.Module):
    def __init__(self, w, mode):
        super().__init__()
        self.mode = mode
        self.gate = nn.Sequential(nn.Linear(13, 32), nn.GELU(), nn.Linear(32, 1))
        self.project = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, w), nn.GELU(),
                                     nn.Linear(w, 1024))
        self.register_buffer("scale", torch.ones(10))
        self.register_buffer("tau", torch.tensor(1.0))

    def forward(self, tokens, region, ref, local):
        h = median_context(local, ref)
        support = ref.sum(-1)
        stats = torch.cat([h, support[..., None] / 256,
                           torch.diff(h, dim=1, prepend=h[:, :1]).abs().mean(-1, keepdim=True),
                           (median_context(local[:, :, ::2], ref[:, :, ::2]) -
                            median_context(local[:, :, 1::2], ref[:, :, 1::2])).abs().mean(-1, keepdim=True)], -1)
        q = self.gate(stats).squeeze(-1).float().sigmoid()
        weight = ref.float() / support.clamp_min(1).unsqueeze(-1)
        pooled = region @ tokens
        mu = weight.unsqueeze(-2) @ tokens
        std = ((weight.unsqueeze(-2) @ tokens.square()).float() - mu.float().square()).clamp_min(.01).sqrt()
        z = self.project((pooled[:, :, :2] - mu) / std)
        confidence = q if self.mode == "free" else q.detach()
        if self.mode in ("absolute", "constant"):
            confidence = torch.full_like(q, float(self.mode == "constant"))
        z = z * (confidence * (support >= 12))[..., None, None]
        return torch.cat([pooled[:, :, :2] + z, pooled[:, :, 2:]], dim=2), q, h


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
        for block in self.blocks:
            x = x + block(x * valid[:, None])
        y = self.head(x).float()
        logits = y[:, 0].masked_fill(~valid, -1e4)
        score = (torch.logsumexp(3 * logits, 1) - valid.sum(1).clamp_min(1).log()) / 3
        return score, logits, F.softplus(y[:, 1:].transpose(1, 2))


class HoSTV5(nn.Module):
    def __init__(self, width=256, mode="paired", fast=True):
        super().__init__()
        self.frozen = Frozen()
        self.fast = fast
        self.depth = nn.Parameter(torch.zeros(2))
        self.speech_depth = nn.Parameter(torch.zeros(2))
        self.ref = Reference(width, mode)
        self.down = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        def attention():
            return nn.TransformerEncoderLayer(width, 4, 2 * width, .1, "gelu",
                                              batch_first=True, norm_first=True)
        self.space, self.time = attention(), attention()
        self.up = nn.Linear(width, 1024)
        self.vis_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 128))
        self.mouth = Mouth()
        self.video = Timeline(640, width)
        self.audio = Timeline(1024, width)
        axis = torch.arange(16) * 16 + 8
        self.register_buffer("grid", torch.cartesian_prod(axis, axis).flip(-1).float())

    def train(self, mode=True):
        super().train(mode)
        self.frozen.eval()
        return self

    def forward(self, batch):
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255
        b, t = rgb.shape[:2]
        skip_audio = (not self.training) and (not bool(batch["amask"].any().item()))
        vision, speech = self.frozen(rgb, batch["audio"], batch["amask"], skip_audio=skip_audio)
        z = (vision * self.depth.softmax(0).view(1, 1, 2, 1, 1)).sum(2)
        idx = (torch.arange(t, device=z.device) * 6.25).round().long()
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
        low = F.interpolate(low * context_mask[:, None], size=80, mode="linear", align_corners=False)
        if self.fast:
            fast = self.mouth(batch["mouth"], batch["visible"])
        else:
            fast = low.new_zeros((b, 128, 80))
        vm = F.interpolate(batch["valid"][:, None].float(), size=80, mode="nearest")[:, 0].bool()
        video = self.video(torch.cat([low, fast], 1), vm)
        if skip_audio:
            am = torch.zeros_like(vm)
            audio = (
                video[0].new_full(video[0].shape, -1e4),
                video[1].new_full(video[1].shape, -1e4),
                video[2].new_zeros(video[2].shape),
            )
        else:
            a = (speech * self.speech_depth.softmax(0).view(1, 2, 1, 1)).sum(1)
            am = batch["amask"].view(b, 80, 800).any(-1)
            audio = self.audio(a.transpose(1, 2), am)
        return dict(score=torch.stack([video[0], audio[0]], 1),
                    logits=torch.stack([video[1], audio[1]], 1),
                    bounds=torch.stack([video[2], audio[2]], 1),
                    valid=torch.stack([vm, am], 1), q=q, h=h,
                    support=(ref.sum(-1) >= 12) & context_mask)


def timeline(path, start, visual_only=False):
    frames, timestamps = [], []
    samples = np.zeros(64000, np.float32)
    amask = np.zeros(64000, bool)
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        origin = float((v.start_time or 0) * v.time_base)
        streams = [v]
        has_aud = (not visual_only) and bool(c.streams.audio)
        if has_aud:
            streams.append(c.streams.audio[0])
        if start > 1:
            c.seek(int((start + origin) * 1e6), backward=True)
        resample = av.AudioResampler(format="fltp", layout="mono", rate=16000) if has_aud else None
        for f in c.decode(*streams):
            if f.time is None:
                continue
            t = f.time - origin - start
            if t > 4.2:
                break
            if isinstance(f, av.VideoFrame):
                if -0.05 <= t < 4 and (not timestamps or t - timestamps[-1] > 0.019):
                    frames.append(f.reformat(width=256, height=256, format="rgb24").to_ndarray())
                    timestamps.append(t)
            elif t > -1:
                for y in resample.resample(f):
                    idx = round((y.time - origin - start) * 16000)
                    lo, hi = max(0, idx), min(idx + y.samples, 64000)
                    if hi > lo:
                        samples[lo:hi] = y.to_ndarray()[0, lo - idx:hi - idx]
                        amask[lo:hi] = True
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    ts = np.asarray(timestamps)
    grid = np.arange(100) / 25
    index = abs(ts[:, None] - grid).argmin(axis=0)
    valid = abs(ts[index] - grid) <= 0.065
    return np.stack([frames[i] for i in index]), valid, samples, amask


def regions(rgb, valid):
    if not hasattr(LOCAL, "detector"):
        LOCAL.detector = cv2.FaceDetectorYN.create(str(ROOT / "yunet.onnx"), "", (256, 256), 0.6)
    points, last = [], None
    for i in range(0, 100, 8):
        if not valid[i]:
            continue
        faces = LOCAL.detector.detect(cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR))[1]
        if faces is None:
            continue
        if last is None:
            f = max(faces, key=lambda x: x[2] * x[3] * x[-1])
        else:
            f = min(faces, key=lambda x: np.linalg.norm(x[:2] + x[2:4] / 2 - last))
        last = f[:2] + f[2:4] / 2
        mouth = (f[10:12] + f[12:14]) / 2
        points.append([i, *last, f[2], f[3], *mouth])
    if not points:
        points = [[-200, 128, 128, 160, 180, 128, 164]]
    p = np.array(points)
    grid = np.arange(100)
    ok = valid & (np.min(abs(grid[:, None] - p[:, 0]), axis=1) <= 9)
    track = np.stack([np.interp(grid, p[:, 0], col) for col in p.T[1:]], axis=1)
    crops = np.zeros((100, 112, 112, 3), np.uint8)
    for i in np.flatnonzero(ok):
        _, _, w, h, x, y = track[i]
        side = max(16, int(0.75 * max(w, h)))
        crops[i] = cv2.resize(cv2.getRectSubPix(rgb[i], (side, side), (x, y)), (112, 112))
    return crops, track.astype(np.float32), ok


def inputs(path, start, visual_only=False):
    frames, valid, audio, amask = timeline(path, start, visual_only=visual_only)
    mouth, track, visible = regions(frames, valid)
    idx = np.round(np.arange(16) * 6.25).astype(int)
    return dict(context=frames[idx], track=track[idx], mouth=mouth, visible=visible,
                valid=valid, audio=audio, amask=amask)
