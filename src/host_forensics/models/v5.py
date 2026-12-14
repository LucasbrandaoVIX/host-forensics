"""HoST v5.1. Multi-layer frozen DINOv3 + WavLM, SRM fast mouth branch, reference gating, and de-polarization."""
import torch
from torch import nn
from torch.nn import functional as F


def mean_valid(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


ENCODERS = {
    "facebook/dinov3-vitl16-pretrain-lvd1689m": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
    "microsoft/wavlm-large": "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c",
}
TAP_LAYERS = (6, 12, 18, 24)


def encoder(name):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(name, revision=ENCODERS[name], local_files_only=True)
    if m.config.hidden_size != 1024 or m.config.num_hidden_layers != 24:
        raise ValueError(f"Unexpected encoder configuration for {name}")
    return m.requires_grad_(False).eval()


class Frozen(nn.Module):
    def __init__(self, vision_chunk=256):
        super().__init__()
        self.vision = encoder("facebook/dinov3-vitl16-pretrain-lvd1689m")
        self.speech = encoder("microsoft/wavlm-large")
        self.vision_chunk = vision_chunk
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    @torch.no_grad()
    def forward(self, frames, wave, mask):
        b, t = frames.shape[:2]
        feats = []
        x = (frames.flatten(0, 1) - self.mean) / self.std
        for chunk in x.split(self.vision_chunk):
            out = self.vision(chunk, output_hidden_states=True)
            taps = []
            for idx in TAP_LAYERS:
                h = out.last_hidden_state[:, -256:] if idx == 24 else F.layer_norm(
                    out.hidden_states[idx][:, -256:], (1024,))
                taps.append(h)
            feats.append(torch.stack(taps, 1))
            del out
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
        return torch.cat(feats).view(b, t, len(TAP_LAYERS), 256, 1024), speech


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
    return torch.stack([k1, k2, k3], dim=0).unsqueeze(1)  # (3, 1, 5, 5)


class Mouth(nn.Module):
    """Native-resolution 20 Hz mouth CNN with SRM forensic high-pass filters + RGB + delta."""

    def __init__(self):
        super().__init__()
        self.register_buffer("srm", _srm_kernels())
        # Input: 3 RGB + 3 temporal delta + 3 SRM high-pass = 9 channels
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
    def __init__(self, w, mode):
        super().__init__()
        self.mode = mode
        self.gate = nn.Sequential(nn.Linear(13, 32), nn.GELU(), nn.Linear(32, 1))
        # Preserve anomaly amplitude without per-token LayerNorm erasure (v1-v4 SHDC insight).
        self.project = nn.Sequential(nn.Linear(1024, w), nn.GELU(), nn.Linear(w, 1024))
        self.out_gain = nn.Parameter(torch.ones(1024))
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
        # Bounded Z-residual keeps full Mahalanobis amplitude while staying numerically stable.
        z_norm = 10.0 * torch.tanh(((pooled[:, :, :2].float() - mu.float()) / std) / 10.0)
        z = self.project(z_norm.to(tokens.dtype)) * self.out_gain.to(tokens.dtype)
        confidence = q if self.mode == "free" else q.detach()
        if self.mode in ("absolute", "constant"):
            confidence = torch.full_like(q, float(self.mode == "constant"))
        z = z * (confidence * (support >= 12)).to(tokens.dtype)[..., None, None]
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
        # Explicit mask guarantees silent/empty streams never leak -9998.54 into calibration.
        score = torch.where(has_valid, raw_score, torch.full_like(raw_score, -1e4))
        return score, logits, F.softplus(y[:, 1:].transpose(1, 2)), has_valid


class HoSTV5(nn.Module):
    def __init__(self, width=256, mode="paired", fast=True, vision_chunk=256):
        super().__init__()
        self.frozen = Frozen(vision_chunk=vision_chunk)
        self.fast = fast
        self.depth = nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.speech_depth = nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.ref = Reference(width, mode)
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
        self.audio = Timeline(1024, width)
        axis = torch.arange(16) * 16 + 8
        self.register_buffer("grid", torch.cartesian_prod(axis, axis).flip(-1).float())

    def train(self, mode=True):
        super().train(mode)
        self.frozen.eval()
        return self

    def forward(self, batch):
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255.0
        b, t = rgb.shape[:2]
        vision, speech = self.frozen(rgb, batch["audio"], batch["amask"])
        z = (vision * self.depth.softmax(0).view(1, 1, -1, 1, 1)).sum(2)
        a = (speech * self.speech_depth.softmax(0).view(1, -1, 1, 1)).sum(1)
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
        am = batch["amask"].view(b, 80, 800).any(-1)
        video = self.video(torch.cat([low, fast], 1), vm)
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


def objective(out, batch, ref, rank_weight, pol_weight=0.15):
    scores, labels = out["score"], batch["labels"]
    has_valid = out["has_valid"]
    y = labels.clamp_min(0)
    track = mean_valid(
        F.binary_cross_entropy_with_logits(scores, y, reduction="none"),
        (labels >= 0) & has_valid,
    )
    changed = (labels[0::2] == 0) & (labels[1::2] == 1) & has_valid[0::2] & has_valid[1::2]
    rank = mean_valid(F.relu(1.0 + scores[0::2] - scores[1::2]), changed)

    # Balanced focal loss ONLY on corpora with explicit temporal labels (event >= 0).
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

    # Cross-domain genuine logit de-polarization (aligns genuine thresholds across corpora).
    pol_terms = []
    for k in range(2):
        clean_k = (labels[:, k] == 0) & has_valid[:, k]
        if clean_k.sum() >= 2:
            pol_terms.append(scores[clean_k, k].var(unbiased=False))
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
