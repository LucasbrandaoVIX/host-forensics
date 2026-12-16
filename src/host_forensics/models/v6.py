"""HoST v6 visual-only architecture:
- Frozen DINOv3-ViT-L/16 + principal-subspace-preserving Orthogonal SVD-LoRA (Effort-style)
- Patch-level Dual-Host-Norm SHDC over all 256 spatial tokens (with anchor + reliability gating)
- Spatio-temporal patch aggregator + 16x16 spatial anomaly mask head + top-k anomaly pooling
- Host-normalized 20 Hz native mouth/forensic stream (mouth vs. same-frame host-ring contrast)
- Decoupled 20 Hz temporal localization head (event + bounds) and video detection head (peak + clip)
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from host_forensics.models.v5 import (
    TAP_LAYERS,
    VISION_ENCODER,
    VISUAL_ENCODERS,
    _srm_kernels,
    conformal_quantile,
    decide_tracks,
    encoder,
    fit_calibration,
    lowlevel,
    masks,
    mean_valid,
    median_context,
)


class OrthogonalSVDLoRA(nn.Module):
    """Principal-subspace-orthogonal low-rank adaptation (Effort, ICML 2025).

    Restricts learned forensic updates to the orthogonal complement of the top-k singular
    subspaces (U_k, V_k) of pretrained weight W_0 so fine-tuning preserves cross-domain
    semantic invariance of DINOv3.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, principal_rank: int = 64, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        out_f, in_f = base.weight.shape
        self.rank = rank
        self.scale = alpha / float(rank)

        kp = min(principal_rank, min(out_f, in_f) - 1)
        with torch.no_grad():
            w = base.weight.detach().float()
            if w.device.type == "cpu" and torch.cuda.is_available() and min(out_f, in_f) >= 256:
                u, _, vh = torch.linalg.svd(w.cuda(), full_matrices=False)
                u_k = u[:, :kp].cpu().contiguous()
                v_k = vh[:kp, :].T.cpu().contiguous()
            else:
                u, _, vh = torch.linalg.svd(w, full_matrices=False)
                u_k = u[:, :kp].contiguous()
                v_k = vh[:kp, :].T.contiguous()

        self.register_buffer("u_k", u_k, persistent=False)
        self.register_buffer("v_k", v_k, persistent=False)

        self.lora_a = nn.Parameter(torch.empty(rank, in_f))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self._merged_weight = None

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._merged_weight = None
        return self

    def _ortho_factors(self):
        a = self.lora_a.float()
        b = self.lora_b.float()
        a_perp = a - (a @ self.v_k) @ self.v_k.T
        b_perp = (b - self.u_k @ (self.u_k.T @ b)) * self.scale
        return a_perp, b_perp

    def forward(self, x):
        if not self.training:
            if (
                self._merged_weight is None
                or self._merged_weight.device != x.device
                or self._merged_weight.dtype != x.dtype
            ):
                with torch.no_grad():
                    a_eff, b_eff = self._ortho_factors()
                    w = self.base.weight.float() + (b_eff @ a_eff).to(self.base.weight.device)
                    self._merged_weight = w.to(device=x.device, dtype=x.dtype)
            bias = self.base.bias.to(dtype=x.dtype) if self.base.bias is not None else None
            return F.linear(x, self._merged_weight, bias)

        base_out = self.base(x)
        a_eff, b_eff = self._ortho_factors()
        delta = F.linear(F.linear(x, a_eff.to(x.dtype)), b_eff.to(x.dtype))
        return base_out + delta


def _discover_vision_layers(vision: nn.Module):
    for path in ("model.layer", "layer", "encoder.layer"):
        try:
            sub = vision.get_submodule(path)
            if isinstance(sub, nn.ModuleList) and len(sub) == 24:
                return sub
        except AttributeError:
            continue
    raise ValueError(f"Could not locate 24 transformer layers in {type(vision).__name__}")


def _inject_ortho_lora(vision: nn.Module, lora_rank: int, lora_blocks: int, principal_rank: int):
    if lora_rank <= 0 or lora_blocks <= 0:
        return
    layers = _discover_vision_layers(vision)
    for i in range(24 - lora_blocks, 24):
        attn = layers[i].attention
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(attn, pname, None)
            if isinstance(orig, nn.Linear):
                setattr(
                    attn, pname,
                    OrthogonalSVDLoRA(orig, rank=lora_rank, principal_rank=principal_rank, alpha=float(2 * lora_rank)),
                )


class FrozenDINOv3Ortho(nn.Module):
    """Visual-only frozen DINOv3-L/16 with Orthogonal SVD-LoRA on top blocks and 4-depth fusion."""

    def __init__(self, vision_chunk=128, lora_rank=8, lora_blocks=6, principal_rank=64, vision_model=None):
        super().__init__()
        self.vision = vision_model if vision_model is not None else encoder(VISION_ENCODER)
        self.vision.requires_grad_(False).eval()
        self.vision_chunk = vision_chunk
        self.lora_rank = lora_rank
        _inject_ortho_lora(self.vision, lora_rank=lora_rank, lora_blocks=lora_blocks, principal_rank=principal_rank)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, frames, depth_weights):
        grad_ctx = torch.enable_grad() if (self.lora_rank > 0 and self.training) else torch.no_grad()
        with grad_ctx:
            b, t = frames.shape[:2]
            x = (frames.flatten(0, 1) - self.mean) / self.std
            w_d = depth_weights.softmax(0)
            feats = []
            for chunk in x.split(self.vision_chunk):
                out = self.vision(chunk, output_hidden_states=True)
                fused = None
                for i, idx in enumerate(TAP_LAYERS):
                    h = out.last_hidden_state[:, -256:] if idx == 24 else F.layer_norm(
                        out.hidden_states[idx][:, -256:], (1024,)
                    )
                    term = h * w_d[i]
                    fused = term if fused is None else (fused + term)
                feats.append(fused)
                del out
            return torch.cat(feats, dim=0).view(b, t, 256, 1024)


class PatchDualHostSHDC(nn.Module):
    """Patch-level Dual-Host-Norm SHDC preserving all 256 spatial patch tokens per frame.

    Combines:
      1. Geometric outside-face host mask (`ref`) refined by a median-normalized pristine anchor gate
         (resistant to secondary faces or cluttered backgrounds).
      2. Paired low-level reliability gate `q_t` (smoothly attenuates differential residual when
         host background is unreliable or missing).
      3. Per-patch Dual-Host-Norm: host-centered directional semantics + bounded affine-invariant
         standardized residual, projected cleanly to model width.
    """

    def __init__(self, width=256, mode="paired"):
        super().__init__()
        self.mode = mode
        # Per-patch pristine anchor gate (invariant to per-clip affine channel shifts via median/std norm)
        self.anchor_gate = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # Per-frame local reliability gate (strictly local non-ViT features)
        self.gate = nn.Sequential(nn.Linear(13, 32), nn.GELU(), nn.Linear(32, 1))
        # Bounded standardized differential MLP
        self.diff_proj = nn.Sequential(
            nn.Linear(1024, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.sem_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, width),
        )
        self.abs_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, width),
        )
        self.sem_gain = nn.Parameter(torch.full((width,), 0.7))
        self.diff_gain = nn.Parameter(torch.ones(width))
        self.register_buffer("scale", torch.ones(10))
        self.register_buffer("tau", torch.tensor(1.0))

    def forward(self, tokens, ref, local):
        """tokens: (B, T, 256, 1024), ref: (B, T, 256) bool outside-face host mask, local: (B, T, 256, 5)."""
        h = median_context(local, ref)
        support = ref.sum(-1)  # (B, T)
        stats = torch.cat([
            h,
            support[..., None] / 256.0,
            torch.diff(h, dim=1, prepend=h[:, :1]).abs().mean(-1, keepdim=True),
            (median_context(local[:, :, ::2], ref[:, :, ::2]) -
             median_context(local[:, :, 1::2], ref[:, :, 1::2])).abs().mean(-1, keepdim=True),
        ], dim=-1)
        q = self.gate(stats).squeeze(-1).float().sigmoid()  # (B, T)

        # Anchor-weighted uncontaminated host prototype computed in FP32
        z_fp32 = tokens.float()
        tok_med = z_fp32.median(dim=2, keepdim=True).values
        tok_std = z_fp32.std(dim=2, unbiased=False, keepdim=True).clamp_min(0.05)
        z_gate_in = ((z_fp32 - tok_med) / tok_std).to(tokens.dtype)
        alpha = torch.sigmoid(self.anchor_gate(z_gate_in).squeeze(-1)).float()  # (B, T, 256)

        # Restrict host prototype strictly to outside-face patches (`ref`), sharpened by anchor prob
        w_host = (alpha.pow(2.0) + 0.05) * ref.float()
        w_host = w_host / w_host.sum(dim=-1, keepdim=True).clamp_min(1e-5)  # (B, T, 256)

        mu = torch.einsum("btp,btpd->btd", w_host, z_fp32).unsqueeze(2)  # (B, T, 1, 1024)
        centered = z_fp32 - mu
        var = torch.einsum("btp,btpd->btd", w_host, centered.square()).unsqueeze(2)
        sigma = var.clamp_min(0.02).sqrt()

        z_std = 10.0 * torch.tanh((centered / sigma) / 10.0)
        # Per-patch Mahalanobis anomaly scalar (strictly affine-shift invariant!)
        mahal = (centered / sigma).square().mean(dim=-1).clamp_max(25.0).sqrt()  # (B, T, 256)

        h_diff = self.diff_proj(z_std.to(tokens.dtype)) * self.diff_gain.to(tokens.dtype)
        h_sem = self.sem_proj(centered.to(tokens.dtype)) * self.sem_gain.to(tokens.dtype)
        h_abs = self.abs_proj(tokens)

        confidence = q if self.mode == "free" else q.detach()
        if self.mode in ("absolute", "constant"):
            confidence = torch.full_like(q, float(self.mode == "constant"))
        has_sup = (support >= 12)
        gate_w = (confidence * has_sup.float()).to(tokens.dtype)[..., None, None]

        if self.mode == "absolute":
            out = h_abs
        else:
            out = torch.where(
                has_sup[..., None, None],
                h_sem + gate_w * h_diff,
                h_abs,
            )
        return out, alpha, mahal, q, h

    @torch.no_grad()
    def target(self, h):
        d = ((h[0::2] - h[1::2]).abs() / self.scale).mean(-1)
        return torch.exp(-d / self.tau)


class SpatialPatchAggregator(nn.Module):
    """Processes all 256 host-conditioned patches per frame, predicts a 16x16 spatial anomaly mask,
    and produces sharpened top-k anomaly + region-aware temporal frame features."""

    def __init__(self, width=256):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, 256, width) * 0.02)
        sp_layer = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=2 * width, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.spatial = nn.TransformerEncoder(sp_layer, num_layers=2, enable_nested_tensor=False)
        self.mask_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, 1),
        )
        # Fuse sharpened top-k anomaly pooled vector + face/mouth/ring region vectors + scalar evidence
        self.evidence_proj = nn.Sequential(
            nn.Linear(6, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, width),
        )
        self.frame_fuse = nn.Sequential(
            nn.LayerNorm(width * 3),
            nn.Linear(width * 3, width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, width),
        )
        tm_layer = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=2 * width, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(tm_layer, num_layers=2, enable_nested_tensor=False)

    def forward(self, patch_tokens, regions, mahal, alpha, context_mask):
        """patch_tokens: (B, T, 256, W), regions: (B, T, 4, 256) [face, mouth, ring, scene]."""
        b, t, p, w = patch_tokens.shape
        sp_in = patch_tokens.reshape(b * t, p, w) + self.pos_embed.to(patch_tokens.dtype)
        sp_out = self.spatial(sp_in).view(b, t, p, w)

        mask_logits = self.mask_head(sp_out).squeeze(-1)  # (B, T, 256)
        anom_prob = torch.sigmoid(mask_logits.float())

        # Sharpened anomaly-weighted spatial pooling (focuses on localized blending seams / edits)
        attn_w = torch.softmax((mask_logits.float() + 0.5 * mahal) / 0.5, dim=-1).to(sp_out.dtype)
        anom_pool = torch.einsum("btp,btpw->btw", attn_w, sp_out)

        # Region-pooled features: average of face+mouth foreground vs ring+scene background
        reg = regions.to(sp_out.dtype) @ sp_out  # (B, T, 4, W)
        fg_pool = 0.5 * (reg[:, :, 0] + reg[:, :, 1])

        # Strictly affine-invariant scalar anomaly summary (top-10% mask prob, top-10% Mahalanobis,
        # face-vs-ring Mahalanobis gap, mouth-vs-ring gap, mean forged anchor prob)
        k_top = max(1, int(round(0.10 * p)))
        top_anom = torch.topk(anom_prob, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
        top_mahal = torch.topk(mahal, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
        face_m = (regions[:, :, 0] * mahal).sum(-1, keepdim=True)
        mouth_m = (regions[:, :, 1] * mahal).sum(-1, keepdim=True)
        ring_m = (regions[:, :, 2] * mahal).sum(-1, keepdim=True)
        forged_a = (1.0 - alpha).topk(k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
        scalars = torch.cat([
            top_anom, top_mahal, face_m - ring_m, mouth_m - ring_m, face_m, forged_a
        ], dim=-1).to(sp_out.dtype)
        ev_feat = self.evidence_proj(scalars)

        frame_feat = self.frame_fuse(torch.cat([anom_pool, fg_pool, ev_feat], dim=-1))
        pad = ~context_mask
        pad = pad & ~pad.all(1, keepdim=True)
        frame_feat = frame_feat + self.temporal(frame_feat, src_key_padding_mask=pad)
        return frame_feat, mask_logits.view(b, t, 16, 16)


class HostDiffMouth(nn.Module):
    """Host-normalized 20 Hz forensic mouth branch.

    Extracts identical SRM high-pass + RGB + temporal-delta features on BOTH the native
    112x112 mouth crop AND a matched 64x64 same-frame outside-face host-ring crop, then
    feeds their within-frame differential contrast into 20 Hz dilated temporal convolutions.
    Cancels camera/codec noise bias that caused false-alarm spikes in v5.
    """

    def __init__(self, out_dim=128):
        super().__init__()
        self.register_buffer("srm", _srm_kernels())
        self.stem = nn.Sequential(
            nn.Conv2d(9, 32, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, out_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_dim), nn.GELU(),
            nn.Conv2d(out_dim, out_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_dim), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.diff_norm = nn.LayerNorm(out_dim)
        self.mouth_norm = nn.LayerNorm(out_dim)
        self.abs_gate = nn.Parameter(torch.full((out_dim,), 0.25))
        self.fuse = nn.Conv1d(out_dim * 2, out_dim, 1)
        self.temporal = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(out_dim, out_dim, 3, padding=d, dilation=d),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(out_dim, out_dim, 1),
            )
            for d in (1, 2, 4)
        )

    def _encode_stream(self, rgb, visible):
        b, t, h, w, _ = rgb.shape
        x = rgb.permute(0, 1, 4, 2, 3).float() / 255.0
        delta = torch.diff(x, dim=1, prepend=x[:, :1])
        delta[:, 1:] *= (visible[:, :-1] & visible[:, 1:])[:, :, None, None, None]
        gray = x.mean(2, keepdim=True).flatten(0, 1)
        srm_res = F.conv2d(gray, self.srm.to(gray.dtype), padding=2).clamp(-1.0, 1.0)
        inp = torch.cat([x, delta * 4.0, srm_res.view(b, t, 3, h, w) * 4.0], dim=2)
        z = self.stem(inp.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        return z.view(b, t, -1)

    def forward(self, mouth_rgb, host_rgb, visible):
        f_m = self._encode_stream(mouth_rgb, visible)
        f_h = self._encode_stream(host_rgb, visible)
        # Within-frame host-differential contrast cancels codec/compression/sensor shift
        f_diff = self.diff_norm(f_m - f_h)
        f_abs = self.mouth_norm(f_m) * self.abs_gate.to(f_m.dtype)
        z = self.fuse(torch.cat([f_diff, f_abs], dim=-1).transpose(1, 2))
        vis_f = visible[:, None].to(z.dtype)
        for layer in self.temporal:
            z = z + layer(z * vis_f)
        if z.shape[-1] != 80:
            z = F.interpolate(z * vis_f, size=80, mode="linear", align_corners=False)
        else:
            z = z * vis_f
        return z


class DecoupledTimeline(nn.Module):
    """Multi-scale 20 Hz temporal backbone with decoupled localization and video-detection heads.

    - Localization head predicts per-bin `event_logits` and `[left, right]` interval offsets.
    - Detection head combines length-invariant LSE peak evidence (sensitive to 0.35s local edits)
      with a global attention-pooled clip readout (sensitive to subtle full-clip swaps/reenactments)
      so neither task degrades the other.
    """

    def __init__(self, cin, width):
        super().__init__()
        self.project = nn.Conv1d(cin, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(width, width, 1),
            )
            for d in (1, 2, 4, 8)
        )
        # Temporal localization head (event logit + left/right offset)
        self.loc_head = nn.Conv1d(width, 3, 1)
        # Dedicated clip-level global consistency head (attention-pooled across valid bins)
        self.clip_attn = nn.Conv1d(width, 1, 1)
        self.clip_head = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width // 2, 1),
        )
        self.clip_mix = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, valid):
        h = self.project(x)
        vf = valid[:, None].to(h.dtype)
        for block in self.blocks:
            h = h + block(h * vf)

        y = self.loc_head(h).float()
        has_valid = valid.any(1)
        logits = y[:, 0].masked_fill(~valid, -1e4)
        # Length-invariant log-sum-exp peak score over valid bins
        peak_score = (torch.logsumexp(3.0 * logits, 1) - valid.sum(1).clamp_min(1).log()) / 3.0

        # Global clip-level readout combining attention pool + masked mean pool
        a_logits = self.clip_attn(h).squeeze(1).float().masked_fill(~valid, -1e4)
        a_w = torch.softmax(a_logits, dim=1).to(h.dtype)
        attn_pool = torch.einsum("bt,bwt->bw", a_w, h)
        mean_pool = (h * vf).sum(-1) / valid.sum(1, keepdim=True).clamp_min(1).to(h.dtype)
        clip_score = self.clip_head(torch.cat([attn_pool, mean_pool], dim=-1)).squeeze(-1).float()

        mix = torch.sigmoid(self.clip_mix)
        raw_score = (1.0 - mix) * peak_score + mix * clip_score
        score = torch.where(has_valid, raw_score, torch.full_like(raw_score, -1e4))
        return score, logits, F.softplus(y[:, 1:].transpose(1, 2)), has_valid, clip_score


class HoSTV6(nn.Module):
    """Visual-only Patch-Host Spatio-Temporal Forensics Detector & Localizer (HoST v6)."""

    def __init__(
        self,
        width=256,
        mode="paired",
        fast=True,
        vision_chunk=128,
        lora_rank=8,
        lora_blocks=6,
        principal_rank=64,
        vision_model=None,
    ):
        super().__init__()
        self.visual_only = True
        self.width = width
        self.mode = mode
        self.fast = fast
        self.lora_rank = lora_rank
        self.lora_blocks = lora_blocks
        self.principal_rank = principal_rank

        self.frozen = FrozenDINOv3Ortho(
            vision_chunk=vision_chunk,
            lora_rank=lora_rank,
            lora_blocks=lora_blocks,
            principal_rank=principal_rank,
            vision_model=vision_model,
        )
        self.depth = nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.ref = PatchDualHostSHDC(width=width, mode=mode)
        self.aggregator = SpatialPatchAggregator(width=width)
        self.mouth = HostDiffMouth(out_dim=128)
        self.video = DecoupledTimeline(width + 128, width)

        axis = torch.arange(16) * 16 + 8
        self.register_buffer("grid", torch.cartesian_prod(axis, axis).flip(-1).float())

    def train(self, mode=True):
        super().train(mode)
        self.frozen.vision.eval()
        self.frozen.training = mode
        for m in self.frozen.vision.modules():
            if isinstance(m, OrthogonalSVDLoRA):
                m.train(mode)
        return self

    def trainable_state_dict(self):
        return {
            k: v for k, v in self.state_dict().items()
            if (not k.startswith("frozen.")) or (".lora_" in k)
        }

    def load_trainable_state_dict(self, weights):
        # Remap transformers 4.x (`frozen.vision.layer.`) <-> 5.x (`frozen.vision.model.layer.`) LoRA keys.
        expected_keys = set(self.trainable_state_dict().keys())
        remapped = {}
        for k, v in weights.items():
            if k not in expected_keys:
                if k.startswith("frozen.vision.layer."):
                    alt = "frozen.vision.model." + k[len("frozen.vision."):]
                    if alt in expected_keys:
                        k = alt
                elif k.startswith("frozen.vision.model.layer."):
                    alt = "frozen.vision." + k[len("frozen.vision.model."):]
                    if alt in expected_keys:
                        k = alt
            remapped[k] = v
        missing, extra = self.load_state_dict(remapped, strict=False)
        bad_missing = [k for k in missing if (not k.startswith("frozen.")) or (".lora_" in k)]
        if extra or bad_missing:
            raise ValueError(f"Incompatible v6 checkpoint: extra={extra[:5]}, missing={bad_missing[:5]}")

    def forward(self, batch):
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255.0
        b, t = rgb.shape[:2]
        z = self.frozen(rgb, depth_weights=self.depth)  # (B, 16, 256, 1024)

        idx = torch.linspace(0, batch["valid"].shape[1] - 1, t, device=z.device).round().long()
        context_mask = batch["valid"][:, idx]
        regions, ref = masks(batch["track"], self.grid, batch["visible"][:, idx])

        patch_h, alpha, mahal, q, h = self.ref(z, ref, lowlevel(rgb))
        frame_feat, mask_logits = self.aggregator(patch_h, regions, mahal, alpha, context_mask)

        low = frame_feat.transpose(1, 2)  # (B, W, 16)
        low = F.interpolate(
            low * context_mask[:, None].to(low.dtype),
            size=80, mode="linear", align_corners=False,
        )
        if self.fast:
            fast = self.mouth(batch["mouth"], batch["host_ring"], batch["visible"])
        else:
            fast = low.new_zeros((b, 128, 80))

        vm = batch["valid"].bool() if batch["valid"].shape[1] == 80 else (
            F.interpolate(batch["valid"][:, None].float(), size=80, mode="nearest")[:, 0].bool()
        )
        v_score, v_logits, v_bounds, v_has_valid, v_clip = self.video(torch.cat([low, fast], dim=1), vm)

        # Keep 2-track output shape [visual, dummy_audio] for unified HoSTBench & calibration compatibility
        dummy_score = v_score.new_full(v_score.shape, -1e4)
        dummy_logits = v_logits.new_full(v_logits.shape, -1e4)
        dummy_bounds = v_bounds.new_zeros(v_bounds.shape)
        dummy_valid = torch.zeros_like(vm)
        dummy_has_valid = torch.zeros_like(v_has_valid)

        return dict(
            score=torch.stack([v_score, dummy_score], dim=1),
            logits=torch.stack([v_logits, dummy_logits], dim=1),
            bounds=torch.stack([v_bounds, dummy_bounds], dim=1),
            valid=torch.stack([vm, dummy_valid], dim=1),
            has_valid=torch.stack([v_has_valid, dummy_has_valid], dim=1),
            clip_score=v_clip,
            mask_logits=mask_logits,
            q=q,
            h=h,
            support=(ref.sum(-1) >= 12) & context_mask,
        )


def objective_v6(out, batch, ref, rank_weight=0.25, pol_weight=0.35, mask_weight=0.25):
    scores = out["score"][:, 0]
    labels = batch["labels"][:, 0]
    has_valid = out["has_valid"][:, 0]
    y = labels.clamp_min(0)

    # 1. Primary video-level detection BCE (plus auxiliary clip-head BCE for smooth full-clip gradient)
    vis_known = (labels >= 0) & has_valid
    track = mean_valid(F.binary_cross_entropy_with_logits(scores, y, reduction="none"), vis_known)
    clip_bce = mean_valid(F.binary_cross_entropy_with_logits(out["clip_score"], y, reduction="none"), vis_known)
    det_loss = 0.80 * track + 0.20 * clip_bce

    # 2. Paired margin ranking (edited view must outscore matched original view)
    changed = (labels[0::2] == 0) & (labels[1::2] == 1) & has_valid[0::2] & has_valid[1::2]
    rank = mean_valid(F.relu(1.2 - (scores[1::2] - scores[0::2])), changed)

    # 3. Balanced focal + DIoU temporal localization loss on timed corpora (LAV-DF + localized SBV)
    ev_gt = batch["event"][:, 0]
    known_t = (ev_gt >= 0) & out["valid"][:, 0]
    gt_t = ev_gt.clamp_min(0)
    ce = F.binary_cross_entropy_with_logits(out["logits"][:, 0], gt_t, reduction="none")
    pt = torch.exp(-ce)
    alpha_t = 0.75 * gt_t + 0.25 * (1.0 - gt_t)
    event = mean_valid(alpha_t * (1.0 - pt).square() * ce, known_t)

    bx, bt = out["bounds"][:, 0], batch["bounds"][:, 0]
    overlap = torch.minimum(bx, bt).sum(-1)
    union = torch.maximum(bx, bt).sum(-1).clamp_min(1e-5)
    centers = (bx[..., 1] - bx[..., 0] - bt[..., 1] + bt[..., 0]) / 2.0
    diou = mean_valid(1.0 - overlap / union + (centers / union).square(), known_t & (gt_t > 0))

    # 4. Patch-level spatial mask supervision (BCE + soft Dice on SBV + genuine 0-masks)
    pm_gt = batch["patch_mask"]  # (B, 16, 16, 16); -1 = unannotated
    pm_known = pm_gt >= 0
    if pm_known.any():
        pm_y = pm_gt.clamp_min(0)
        pm_logits = out["mask_logits"].float()
        pm_bce = mean_valid(F.binary_cross_entropy_with_logits(pm_logits, pm_y, reduction="none"), pm_known)
        pm_prob = torch.sigmoid(pm_logits) * pm_known.float()
        pm_t = pm_y * pm_known.float()
        inter = (pm_prob * pm_t).sum(dim=(1, 2, 3))
        denom = pm_prob.sum(dim=(1, 2, 3)) + pm_t.sum(dim=(1, 2, 3))
        has_pos_mask = pm_t.sum(dim=(1, 2, 3)) > 0.5
        dice = mean_valid(1.0 - (2.0 * inter + 1.0) / (denom + 1.0), has_pos_mask)
        mask_loss = pm_bce + 0.5 * dice
    else:
        mask_loss = scores.new_zeros(())

    # 5. Cross-corpus genuine score alignment + upper-tail clamp (prevents cross-domain FAR drift)
    clean_v = (labels == 0) & has_valid
    if clean_v.sum() >= 2:
        sc = scores[clean_v]
        global_mu = sc.mean()
        var_term = sc.var(unbiased=False)
        tail_term = F.relu(sc - global_mu.detach() - 1.25).square().mean()
        # Penalize per-corpus genuine mean divergence from the batch genuine mean
        cid = batch.get("corpus_id")
        corpus_shift = scores.new_zeros(())
        if cid is not None:
            c_clean = cid[clean_v]
            shifts = []
            for u in torch.unique(c_clean):
                m_u = c_clean == u
                if m_u.sum() >= 1:
                    shifts.append((sc[m_u].mean() - global_mu.detach()).square())
            if len(shifts) >= 2:
                corpus_shift = torch.stack(shifts).mean()
        pol = var_term + 0.5 * tail_term + 0.5 * corpus_shift
    else:
        pol = scores.new_zeros(())

    # 6. Paired reliability supervision on both views of aligned pairs
    support = out["support"][0::2] & out["support"][1::2]
    drift = (batch["track"][::2, :, :2] - batch["track"][1::2, :, :2]).norm(dim=-1)
    ref_mask = support & (drift < 16.0)
    qstar = ref.target(out["h"])
    ref_edit = mean_valid(F.smooth_l1_loss(out["q"][1::2], qstar, reduction="none", beta=0.1), ref_mask)
    ref_orig = mean_valid(F.smooth_l1_loss(out["q"][0::2], qstar, reduction="none", beta=0.1), ref_mask)
    reference = 0.5 * (ref_edit + ref_orig)

    loss = (
        det_loss
        + 0.50 * (event + diou)
        + rank_weight * rank
        + pol_weight * pol
        + mask_weight * mask_loss
    )
    if ref.mode == "paired":
        loss = loss + 0.10 * reference
    return loss, torch.stack([det_loss, event, diou, rank, mask_loss, reference, pol]).detach()
