"""HoST v6.5 visual-only architecture:
- Frozen DINOv3-ViT-L/16 at 320x320 (20x20 = 400 patches) + Effort-aligned Orthogonal SVD-LoRA (principal_rank=512)
- Spatio-Temporal Dual-Reference SHDC (STHostSHDC): spatial host + per-patch temporal host + supervised alpha + gated/capped h_sem
- SpatialPatchAggregatorV2 with 2D+1D PE, detached/MIL spatial mask head, and affine-invariant spatial+temporal Mahalanobis scalars
- Revived 20 Hz DualRefFastForensics (SRM + constrained Bayar + RGB + delta) with within-face, temporal-median, and host-ring contrasts
- PeakPreservingTimeline (top-5 0.25s peak + top-k/attn clip readout, Branch LayerNorm, DINO-dropout, soft logit cap)
- Anti-FAR multi-task objective with L_anchor, L_host_align, all-corpora genuine event=0, per-event DIoU, and upper-tail clamp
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
from host_forensics.models.v6 import OrthogonalSVDLoRA, _discover_vision_layers, _inject_ortho_lora


def _topk_valid_mean(logits, valid, k=5):
    """Duration-invariant mean of top-k valid temporal bins (k=5 -> 0.25 s at 20 Hz)."""
    masked = logits.float().masked_fill(~valid, -1e4)
    n_valid = valid.sum(dim=1)  # (B,)
    k_eff = min(k, logits.shape[1])
    top_vals = torch.topk(masked, k=k_eff, dim=1).values  # (B, k_eff)
    ranks = torch.arange(k_eff, device=logits.device)[None, :]  # (1, k_eff)
    keep = ranks < n_valid[:, None]
    denom = keep.sum(dim=1).clamp_min(1).float()
    return (top_vals * keep.float()).sum(dim=1) / denom


def lowlevel_grid(rgb):
    """Strictly local non-ViT features pooled onto the 16px patch grid for any H=W divisible by 16."""
    b, t, _, h, w = rgb.shape
    p = (h // 16) * (w // 16)
    x = rgb.flatten(0, 1)
    gray = x.mean(1, keepdim=True)
    high = (gray - F.avg_pool2d(gray, 3, stride=1, padding=1, count_include_pad=False)).abs()
    grad = F.pad((gray[..., 1:] - gray[..., :-1]).abs(), (0, 1))
    return F.avg_pool2d(torch.cat([x, high, grad], 1), 16).view(b, t, 5, p).transpose(2, 3)


class FrozenDINOv3OrthoV65(nn.Module):
    """Frozen DINOv3-L/16 with Effort-aligned Orthogonal SVD-LoRA (principal_rank=512, top 8 blocks)."""

    def __init__(
        self,
        vision_chunk=64,
        lora_rank=8,
        lora_blocks=8,
        principal_rank=512,
        vision_model=None,
    ):
        super().__init__()
        self.vision = vision_model if vision_model is not None else encoder(VISION_ENCODER)
        self.vision.requires_grad_(False).eval()
        self.vision_chunk = vision_chunk
        self.lora_rank = lora_rank
        _inject_ortho_lora(
            self.vision, lora_rank=lora_rank, lora_blocks=lora_blocks, principal_rank=principal_rank,
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, frames, depth_weights):
        grad_ctx = torch.enable_grad() if (self.lora_rank > 0 and self.training) else torch.no_grad()
        with grad_ctx:
            b, t, _, h_in, w_in = frames.shape
            n_patches = (h_in // 16) * (w_in // 16)
            x = (frames.flatten(0, 1) - self.mean) / self.std
            w_d = depth_weights.softmax(0)
            feats = []
            for chunk in x.split(self.vision_chunk):
                out = self.vision(chunk, output_hidden_states=True)
                fused = None
                for i, idx in enumerate(TAP_LAYERS):
                    h = out.last_hidden_state[:, -n_patches:] if idx == 24 else F.layer_norm(
                        out.hidden_states[idx][:, -n_patches:], (1024,)
                    )
                    term = h * w_d[i]
                    fused = term if fused is None else (fused + term)
                feats.append(fused)
                del out
            return torch.cat(feats, dim=0).view(b, t, n_patches, 1024)


class STHostSHDC(nn.Module):
    """Spatio-Temporal Dual-Reference SHDC with supervised anchor gate & bounded/gated semantic residual.

    Combines:
      1. Spatial Host Prototype (mu_sp, sigma_sp) over anchor-weighted outside-face patches `ref`
         -> catches full-clip swaps & reenactments.
      2. Temporal Host Prototype (mu_tm, sigma_tm) per spatial patch position across frames t=1..T
         -> catches brief 0.25-1.5s local edits against the same person's untouched face/mouth frames.
      3. Bounded, q-gated, dropout-regularized semantic residual `h_sem` to prevent OOD FAR spikes.
    """

    def __init__(self, width=256, mode="paired", sem_drop_prob=0.15):
        super().__init__()
        self.mode = mode
        self.sem_drop_prob = float(sem_drop_prob)
        self.anchor_gate = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.gate = nn.Sequential(nn.Linear(13, 32), nn.GELU(), nn.Linear(32, 1))
        self.sp_diff_proj = nn.Sequential(
            nn.Linear(1024, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.tm_diff_proj = nn.Sequential(
            nn.Linear(1024, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.sem_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, width),
            nn.LayerNorm(width),
        )
        self.abs_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, width),
            nn.LayerNorm(width),
        )
        self.sp_diff_gain = nn.Parameter(torch.ones(width))
        self.tm_diff_gain = nn.Parameter(torch.full((width,), 0.8))
        # Bounded via 0.35 * sigmoid(sem_gain_logit) so h_sem cannot dominate affine-invariant h_diff
        self.sem_gain_logit = nn.Parameter(torch.zeros(width))
        self.register_buffer("scale", torch.ones(10))
        self.register_buffer("tau", torch.tensor(1.0))

    def forward(self, tokens, ref, face_mask, context_mask, local):
        b, t, p, _ = tokens.shape
        h = median_context(local, ref)
        support = ref.sum(-1)  # (B, T)
        min_sup = max(12, int(round(0.045 * p)))
        stats = torch.cat([
            h,
            support[..., None] / float(p),
            torch.diff(h, dim=1, prepend=h[:, :1]).abs().mean(-1, keepdim=True),
            (median_context(local[:, :, ::2], ref[:, :, ::2]) -
             median_context(local[:, :, 1::2], ref[:, :, 1::2])).abs().mean(-1, keepdim=True),
        ], dim=-1)
        q = self.gate(stats).squeeze(-1).float().sigmoid()  # (B, T)

        z_fp32 = tokens.float()
        tok_med = z_fp32.median(dim=2, keepdim=True).values
        tok_std = z_fp32.std(dim=2, unbiased=False, keepdim=True).clamp_min(0.05)
        z_gate_in = ((z_fp32 - tok_med) / tok_std).to(tokens.dtype)
        alpha_logits = self.anchor_gate(z_gate_in).squeeze(-1).float()  # (B, T, P)
        alpha = torch.sigmoid(alpha_logits)

        # 1. Spatial host prototype strictly on outside-face patches `ref`
        w_sp = (alpha.pow(2.0) + 0.05) * ref.float()
        w_sp = w_sp / w_sp.sum(dim=-1, keepdim=True).clamp_min(1e-5)
        mu_sp = torch.einsum("btp,btpd->btd", w_sp, z_fp32).unsqueeze(2)
        centered_sp = z_fp32 - mu_sp
        var_sp = torch.einsum("btp,btpd->btd", w_sp, centered_sp.square()).unsqueeze(2)
        sigma_sp = var_sp.clamp_min(0.02).sqrt()
        z_sp_std = 10.0 * torch.tanh((centered_sp / sigma_sp) / 10.0)
        mahal_sp = (centered_sp / sigma_sp).square().mean(dim=-1).clamp_max(25.0).sqrt()

        # 2. Temporal host prototype per patch location across valid frames (t=1..T)
        face_w = face_mask.float() / face_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        frame_alpha = torch.where(
            face_mask.any(dim=-1),
            (alpha * face_w).sum(dim=-1),
            alpha.mean(dim=-1),
        )
        w_tm = (frame_alpha.pow(2.0) + 0.05) * context_mask.float()
        w_tm = w_tm / w_tm.sum(dim=1, keepdim=True).clamp_min(1e-5)
        mu_tm = torch.einsum("bt,btpd->bpd", w_tm, z_fp32).unsqueeze(1)
        centered_tm = z_fp32 - mu_tm
        var_tm = torch.einsum("bt,btpd->bpd", w_tm, centered_tm.square()).unsqueeze(1)
        sigma_tm = var_tm.clamp_min(0.02).sqrt()
        has_tm = context_mask.sum(dim=1) >= 3  # (B,)
        has_tm_f = has_tm[:, None, None].float()
        z_tm_std = (10.0 * torch.tanh((centered_tm / sigma_tm) / 10.0)) * has_tm_f.unsqueeze(-1)
        mahal_tm = (centered_tm / sigma_tm).square().mean(dim=-1).clamp_max(25.0).sqrt() * has_tm_f

        h_sp_diff = self.sp_diff_proj(z_sp_std.to(tokens.dtype)) * self.sp_diff_gain.to(tokens.dtype)
        h_tm_diff = self.tm_diff_proj(z_tm_std.to(tokens.dtype)) * self.tm_diff_gain.to(tokens.dtype)
        h_tm_diff = h_tm_diff * has_tm_f.unsqueeze(-1).to(tokens.dtype)

        sem_gain = (0.35 * torch.sigmoid(self.sem_gain_logit)).to(tokens.dtype)
        h_sem = self.sem_proj(centered_sp.to(tokens.dtype)) * sem_gain
        if self.training and self.sem_drop_prob > 0.0:
            keep_sem = (torch.rand((b, 1, 1, 1), device=tokens.device) >= self.sem_drop_prob).to(tokens.dtype)
            h_sem = h_sem * keep_sem

        h_abs = self.abs_proj(tokens)

        confidence = q if self.mode == "free" else q.detach()
        if self.mode in ("absolute", "constant"):
            confidence = torch.full_like(q, float(self.mode == "constant"))
        has_sup = support >= min_sup
        gate_w = (confidence * has_sup.float()).to(tokens.dtype)[..., None, None]

        if self.mode == "absolute":
            out = h_abs
        else:
            out = torch.where(
                has_sup[..., None, None],
                gate_w * (h_sp_diff + h_sem) + h_tm_diff,
                h_abs + h_tm_diff,
            )
        return dict(
            tokens=out,
            alpha=alpha,
            alpha_logits=alpha_logits,
            mahal_sp=mahal_sp,
            mahal_tm=mahal_tm,
            q=q,
            h=h,
            h_sp_diff=h_sp_diff,
            h_tm_diff=h_tm_diff,
            h_sem=h_sem,
            has_sup=has_sup,
        )

    @torch.no_grad()
    def target(self, h):
        d = ((h[0::2] - h[1::2]).abs() / self.scale).mean(-1)
        return torch.exp(-d / self.tau)


class SpatialPatchAggregatorV2(nn.Module):
    """Spatio-temporal patch aggregator with 2D+1D PE and FA-safe detached anomaly pooling."""

    def __init__(self, width=256, n_patches=400, n_frames=16):
        super().__init__()
        self.pos_embed_sp = nn.Parameter(torch.randn(1, n_patches, width) * 0.02)
        self.pos_embed_tm = nn.Parameter(torch.randn(1, n_frames, width) * 0.02)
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

    def forward(self, patch_tokens, regions, mahal_sp, mahal_tm, alpha, context_mask):
        b, t, p, w = patch_tokens.shape
        sp_pe = self.pos_embed_sp
        if sp_pe.shape[1] != p:
            side_src = int(round(math.sqrt(sp_pe.shape[1])))
            side_dst = int(round(math.sqrt(p)))
            sp_pe = F.interpolate(
                sp_pe.transpose(1, 2).view(1, w, side_src, side_src),
                size=(side_dst, side_dst), mode="bilinear", align_corners=False,
            ).flatten(2).transpose(1, 2)
        sp_in = patch_tokens.reshape(b * t, p, w) + sp_pe.to(patch_tokens.dtype)
        sp_out = self.spatial(sp_in).view(b, t, p, w)

        mask_logits = self.mask_head(sp_out).squeeze(-1)  # (B, T, P)

        # Detached mask + affine-invariant spatial & temporal Mahalanobis pooling (breaks FA feedback loop)
        pool_score = 0.4 * mask_logits.detach().float().clamp(-6.0, 6.0) + 0.6 * mahal_sp + 0.6 * mahal_tm
        attn_w = torch.softmax(pool_score / 0.7, dim=-1).to(sp_out.dtype)
        anom_pool = torch.einsum("btp,btpw->btw", attn_w, sp_out)

        reg = regions.to(sp_out.dtype) @ sp_out  # (B, T, 4, W)
        fg_pool = 0.5 * (reg[:, :, 0] + reg[:, :, 1])

        # Strictly affine-invariant scalar evidence (no raw SBV-only mask top-k feeding clip_head!)
        k_top = max(1, int(round(0.10 * p)))
        top_mahal_sp = torch.topk(mahal_sp, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
        top_mahal_tm = torch.topk(mahal_tm, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
        face_sp = (regions[:, :, 0] * mahal_sp).sum(-1, keepdim=True)
        mouth_sp = (regions[:, :, 1] * mahal_sp).sum(-1, keepdim=True)
        ring_sp = (regions[:, :, 2] * mahal_sp).sum(-1, keepdim=True)
        mouth_tm = (regions[:, :, 1] * mahal_tm).sum(-1, keepdim=True)
        ring_tm = (regions[:, :, 2] * mahal_tm).sum(-1, keepdim=True)
        forged_a = ((1.0 - alpha) * regions[:, :, 0]).sum(-1, keepdim=True)
        scalars = torch.cat([
            top_mahal_sp,
            top_mahal_tm,
            face_sp - ring_sp,
            mouth_sp - ring_sp,
            mouth_tm - ring_tm,
            forged_a,
        ], dim=-1).to(sp_out.dtype)
        ev_feat = self.evidence_proj(scalars)

        frame_feat = self.frame_fuse(torch.cat([anom_pool, fg_pool, ev_feat], dim=-1))
        tm_pe = self.pos_embed_tm[:, :t].to(frame_feat.dtype)
        pad = ~context_mask
        pad = pad & ~pad.all(1, keepdim=True)
        frame_feat = frame_feat + self.temporal(frame_feat + tm_pe, src_key_padding_mask=pad)
        side = int(round(math.sqrt(p)))
        return frame_feat, mask_logits.view(b, t, side, side)


class ConstrainedBayarConv2d(nn.Module):
    """Zero-DC Bayar constrained forensic prediction-error filter (5x5, center=-1, outer sum=+1)."""

    def __init__(self, out_channels=3):
        super().__init__()
        self.raw = nn.Parameter(torch.randn(out_channels, 1, 5, 5) * 0.05)
        mask = torch.ones(1, 1, 5, 5)
        mask[:, :, 2, 2] = 0.0
        self.register_buffer("outer_mask", mask)
        center = torch.zeros(1, 1, 5, 5)
        center[:, :, 2, 2] = -1.0
        self.register_buffer("center_val", center)

    def forward(self, gray):
        w_outer = F.softplus(self.raw.float()) * self.outer_mask
        w_outer = w_outer / w_outer.sum(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        kernel = (w_outer + self.center_val).to(gray.dtype)
        return F.conv2d(gray, kernel, padding=2).clamp(-1.0, 1.0)


class _SEBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, max(16, ch // 4), 1),
            nn.GELU(),
            nn.Conv2d(max(16, ch // 4), ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class DualRefFastForensics(nn.Module):
    """Revived 20 Hz native-resolution forensic stream with three pixel-scale-matched self-references:
      1. c_lip  = LN(f_mouth - f_upper_face)   -> lip-sync contrast immune to webcam background clutter
      2. c_temp = LN(f_mouth - med_t(f_mouth)) -> temporal anomaly exposing 0.20-1.5s local mouth edits
      3. c_swap = LN(f_upper_face - f_host)    -> native-HD face-vs-host swap contrast
    Includes an auxiliary fast-only detection/event head so DINOv3 cannot starve this stream.
    """

    def __init__(self, out_dim=160):
        super().__init__()
        self.out_dim = out_dim
        self.register_buffer("srm", _srm_kernels())
        self.bayar = ConstrainedBayarConv2d(out_channels=3)
        self.stem = nn.Sequential(
            nn.Conv2d(12, 32, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, out_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_dim), nn.GELU(),
            _SEBlock(out_dim),
            nn.AdaptiveAvgPool2d(1),
        )
        self.lip_norm = nn.LayerNorm(out_dim)
        self.temp_norm = nn.LayerNorm(out_dim)
        self.swap_norm = nn.LayerNorm(out_dim)
        self.abs_norm = nn.LayerNorm(out_dim)
        self.abs_logit = nn.Parameter(torch.zeros(out_dim))
        self.fuse = nn.Conv1d(out_dim * 4, out_dim, 1)
        self.temporal = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(out_dim, out_dim, 3, padding=d, dilation=d),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(out_dim, out_dim, 1),
            )
            for d in (1, 2, 4)
        )
        self.aux_head = nn.Conv1d(out_dim, 1, 1)

    def _encode_stream(self, rgb, visible):
        b, t, h, w, _ = rgb.shape
        x = rgb.permute(0, 1, 4, 2, 3).float() / 255.0
        delta = torch.diff(x, dim=1, prepend=x[:, :1])
        delta[:, 1:] *= (visible[:, :-1] & visible[:, 1:])[:, :, None, None, None]
        gray = x.mean(2, keepdim=True).flatten(0, 1)
        srm_res = F.conv2d(gray, self.srm.to(gray.dtype), padding=2).clamp(-1.0, 1.0)
        bayar_res = self.bayar(gray)
        inp = torch.cat([
            x,
            delta * 4.0,
            srm_res.view(b, t, 3, h, w) * 4.0,
            bayar_res.view(b, t, 3, h, w) * 4.0,
        ], dim=2)
        z = self.stem(inp.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        return z.view(b, t, -1)

    def forward(self, mouth_rgb, upper_rgb, host_rgb, visible, valid):
        f_m = self._encode_stream(mouth_rgb, visible)
        f_u = self._encode_stream(upper_rgb, visible)
        f_h = self._encode_stream(host_rgb, visible)

        # Temporal median of mouth features across visible frames (detached host prototype; zero NaN-grad risk)
        with torch.no_grad():
            fm_fp32 = f_m.detach().float()
            fm_masked = fm_fp32.masked_fill(~visible[..., None], float("nan"))
            fm_med = fm_masked.nanmedian(dim=1, keepdim=True).values.nan_to_num(0.0).to(f_m.dtype)
        has_tm = (visible.sum(dim=1) >= 6)[:, None, None].to(f_m.dtype)

        c_lip = self.lip_norm(f_m - f_u)
        c_temp = self.temp_norm((f_m - fm_med) * has_tm) * has_tm
        c_swap = self.swap_norm(f_u - f_h)
        c_abs = self.abs_norm(f_m) * (0.20 * torch.sigmoid(self.abs_logit)).to(f_m.dtype)

        z = self.fuse(torch.cat([c_lip, c_temp, c_swap, c_abs], dim=-1).transpose(1, 2))
        vis_f = visible[:, None].to(z.dtype)
        for layer in self.temporal:
            z = z + layer(z * vis_f)
        if z.shape[-1] != 80:
            z = F.interpolate(z * vis_f, size=80, mode="linear", align_corners=False)
            aux_valid = F.interpolate((visible & valid)[:, None].float(), size=80, mode="nearest")[:, 0].bool()
        else:
            z = z * vis_f
            aux_valid = visible & valid

        aux_logits = self.aux_head(z).squeeze(1).float().masked_fill(~aux_valid, -1e4)
        aux_has_valid = aux_valid.any(dim=1)
        aux_raw = _topk_valid_mean(aux_logits, aux_valid, k=5)
        aux_score = torch.where(aux_has_valid, 8.0 * torch.tanh(aux_raw / 8.0), torch.full_like(aux_raw, -1e4))
        return z, aux_score, aux_logits, aux_valid, aux_has_valid


class PeakPreservingTimeline(nn.Module):
    """Balanced dual-branch 20 Hz timeline with duration-invariant top-5 peak readout,
    top-k/attention clip head (zero mean_pool dilution), DINO branch dropout, and soft logit cap."""

    def __init__(self, low_dim, fast_dim, width, dino_drop_prob=0.15):
        super().__init__()
        self.dino_drop_prob = float(dino_drop_prob)
        self.low_norm = nn.LayerNorm(low_dim)
        self.fast_norm = nn.LayerNorm(fast_dim)
        self.low_scale = nn.Parameter(torch.ones(low_dim))
        self.fast_scale = nn.Parameter(torch.ones(fast_dim))
        self.project = nn.Conv1d(low_dim + fast_dim, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(width, width, 1),
            )
            for d in (1, 2, 4, 8)
        )
        self.loc_head = nn.Conv1d(width, 3, 1)
        self.clip_attn = nn.Conv1d(width, 1, 1)
        self.clip_head = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width // 2, 1),
        )
        # Constrained to mix in [0.15, 0.45] -> peak_score always carries 55-85% weight
        self.clip_mix = nn.Parameter(torch.tensor(0.0))

    def forward(self, low, fast, valid, has_fast=True):
        # Channel-normalize both branches per 20 Hz bin so DINO norm cannot drown out fast stream
        low_n = (self.low_norm(low.transpose(1, 2)) * self.low_scale.to(low.dtype)).transpose(1, 2)
        fast_n = (self.fast_norm(fast.transpose(1, 2)) * self.fast_scale.to(fast.dtype)).transpose(1, 2)
        if not has_fast:
            fast_n = torch.zeros_like(fast_n)
        elif self.training and self.dino_drop_prob > 0.0:
            b = low_n.shape[0]
            keep_dino = (torch.rand((b, 1, 1), device=low_n.device) >= self.dino_drop_prob).to(low_n.dtype)
            low_n = low_n * keep_dino

        h = self.project(torch.cat([low_n, fast_n], dim=1))
        vf = valid[:, None].to(h.dtype)
        for block in self.blocks:
            h = h + block(h * vf)

        y = self.loc_head(h).float()
        has_valid = valid.any(1)
        logits = y[:, 0].masked_fill(~valid, -1e4)
        peak_score = _topk_valid_mean(logits, valid, k=5)

        # Peak-preserving global readout: attention pool + top-8 (10%) bins ranked by detached logits
        a_logits = self.clip_attn(h).squeeze(1).float().masked_fill(~valid, -1e4)
        a_w = torch.softmax(a_logits, dim=1).to(h.dtype)
        attn_pool = torch.einsum("bt,bwt->bw", a_w, h)

        k_top = min(8, h.shape[-1])
        top_idx = torch.topk(logits.detach(), k=k_top, dim=1).indices  # (B, k_top)
        h_top = torch.gather(h, 2, top_idx[:, None, :].expand(-1, h.shape[1], -1))
        top_valid = torch.gather(valid, 1, top_idx).float()
        top_pool = (h_top * top_valid[:, None, :].to(h.dtype)).sum(-1) / top_valid.sum(1, keepdim=True).clamp_min(1.0).to(h.dtype)

        clip_raw = self.clip_head(torch.cat([attn_pool, top_pool], dim=-1)).squeeze(-1).float()

        mix = 0.15 + 0.30 * torch.sigmoid(self.clip_mix)
        raw_score = (1.0 - mix) * peak_score + mix * clip_raw
        # Soft monotonic logit cap at +/-8.0 eliminates extreme +12 outlier spikes
        capped_score = 8.0 * torch.tanh(raw_score / 8.0)
        capped_peak = 8.0 * torch.tanh(peak_score / 8.0)
        capped_clip = 8.0 * torch.tanh(clip_raw / 8.0)

        score = torch.where(has_valid, capped_score, torch.full_like(capped_score, -1e4))
        return score, logits, F.softplus(y[:, 1:].transpose(1, 2)), has_valid, capped_peak, capped_clip


class HoSTV65(nn.Module):
    """Visual-only Native-HD Spatio-Temporal Patch-Host Detector & Localizer (HoST v6.5)."""

    def __init__(
        self,
        width=256,
        mode="paired",
        fast=True,
        ctx_size=320,
        vision_chunk=64,
        lora_rank=8,
        lora_blocks=8,
        principal_rank=512,
        dino_drop_prob=0.15,
        sem_drop_prob=0.15,
        vision_model=None,
    ):
        super().__init__()
        self.visual_only = True
        self.width = width
        self.mode = mode
        self.fast = fast
        self.ctx_size = ctx_size
        self.patch_grid = ctx_size // 16
        self.n_patches = self.patch_grid * self.patch_grid
        self.lora_rank = lora_rank
        self.lora_blocks = lora_blocks
        self.principal_rank = principal_rank

        self.frozen = FrozenDINOv3OrthoV65(
            vision_chunk=vision_chunk,
            lora_rank=lora_rank,
            lora_blocks=lora_blocks,
            principal_rank=principal_rank,
            vision_model=vision_model,
        )
        self.depth = nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.ref = STHostSHDC(width=width, mode=mode, sem_drop_prob=sem_drop_prob)
        self.aggregator = SpatialPatchAggregatorV2(width=width, n_patches=self.n_patches, n_frames=16)
        self.mouth = DualRefFastForensics(out_dim=160)
        self.video = PeakPreservingTimeline(
            low_dim=width, fast_dim=160, width=width, dino_drop_prob=dino_drop_prob,
        )

        axis = torch.arange(self.patch_grid) * 16 + 8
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
            raise ValueError(f"Incompatible v6.5 checkpoint: extra={extra[:5]}, missing={bad_missing[:5]}")

    def forward(self, batch):
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255.0
        b, t = rgb.shape[:2]
        z = self.frozen(rgb, depth_weights=self.depth)  # (B, 16, P, 1024)

        idx = torch.linspace(0, batch["valid"].shape[1] - 1, t, device=z.device).round().long()
        context_mask = batch["valid"][:, idx]
        vis_ctx = batch["visible"][:, idx]
        regions, ref = masks(batch["track"], self.grid, vis_ctx)
        face_mask = (regions[:, :, 0] > 0) & vis_ctx.unsqueeze(-1)

        shdc = self.ref(z, ref, face_mask, context_mask, lowlevel_grid(rgb))
        frame_feat, mask_logits = self.aggregator(
            shdc["tokens"], regions, shdc["mahal_sp"], shdc["mahal_tm"], shdc["alpha"], context_mask,
        )

        low = frame_feat.transpose(1, 2)  # (B, W, 16)
        low = F.interpolate(
            low * context_mask[:, None].to(low.dtype),
            size=80, mode="linear", align_corners=False,
        )

        vm = batch["valid"].bool() if batch["valid"].shape[1] == 80 else (
            F.interpolate(batch["valid"][:, None].float(), size=80, mode="nearest")[:, 0].bool()
        )
        if self.fast:
            fast, fast_score, fast_logits, fast_valid, fast_has_valid = self.mouth(
                batch["mouth"], batch["upper_face"], batch["host_ring"], batch["visible"], vm,
            )
        else:
            fast = low.new_zeros((b, 160, 80))
            fast_score = low.new_full((b,), -1e4)
            fast_logits = low.new_full((b, 80), -1e4)
            fast_valid = torch.zeros_like(vm)
            fast_has_valid = torch.zeros((b,), dtype=torch.bool, device=low.device)

        v_score, v_logits, v_bounds, v_has_valid, v_peak, v_clip = self.video(
            low, fast, vm, has_fast=self.fast,
        )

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
            peak_score=v_peak,
            clip_score=v_clip,
            fast_score=fast_score,
            fast_logits=fast_logits,
            fast_valid=fast_valid,
            fast_has_valid=fast_has_valid,
            mask_logits=mask_logits,
            alpha=shdc["alpha"],
            alpha_logits=shdc["alpha_logits"],
            h_sp_diff=shdc["h_sp_diff"],
            h_tm_diff=shdc["h_tm_diff"],
            h_sem=shdc["h_sem"],
            ref_mask=ref,
            face_mask=face_mask,
            context_mask=context_mask,
            q=shdc["q"],
            h=shdc["h"],
            support=shdc["has_sup"] & context_mask,
        )


def _smoothed_bce(logits, targets, eps=0.02):
    y_s = targets * (1.0 - eps) + 0.5 * eps
    return F.binary_cross_entropy_with_logits(logits.float(), y_s.float(), reduction="none")


def _genuine_pol_loss(sc, cid, clean_mask):
    """Cross-corpus de-polarization + strong upper-tail & positive-hinge clamp on genuine scores."""
    if clean_mask.sum() < 2:
        return sc.new_zeros(())
    g = sc[clean_mask].float()
    global_mu = g.mean()
    var_term = g.var(unbiased=False)
    # Tight upper-tail clamp (0.90 margin vs 1.25 in v6) + absolute upper ceiling at -0.50
    tail_term = F.relu(g - global_mu.detach() - 0.90).square().mean()
    ceiling_term = F.relu(g + 0.50).square().mean()
    corpus_shift = sc.new_zeros(())
    if cid is not None:
        c_clean = cid[clean_mask]
        shifts = []
        for u in torch.unique(c_clean):
            m_u = c_clean == u
            if m_u.sum() >= 1:
                shifts.append((g[m_u].mean() - global_mu.detach()).square())
        if len(shifts) >= 2:
            corpus_shift = torch.stack(shifts).mean()
    return var_term + 1.0 * tail_term + 0.75 * corpus_shift + 0.50 * ceiling_term


def _event_loss(logits, ev_gt, valid_mask):
    """Combined balanced focal + mild BCE floor so genuine logits are pushed firmly negative."""
    known = (ev_gt >= 0) & valid_mask
    if not known.any():
        return logits.new_zeros(())
    gt = ev_gt.clamp_min(0).float()
    ce = F.binary_cross_entropy_with_logits(logits.float(), gt, reduction="none")
    pt = torch.exp(-ce)
    alpha_t = 0.75 * gt + 0.25 * (1.0 - gt)
    focal = alpha_t * (1.0 - pt).square() * ce
    # Balanced BCE floor prevents vanishing gradient once genuine logit drops to -0.5
    bal_bce = (0.75 * gt + 0.25 * (1.0 - gt)) * ce
    return mean_valid(0.55 * focal + 0.45 * bal_bce, known)


def objective_v65(
    out,
    batch,
    ref,
    rank_weight=0.25,
    pol_weight=0.60,
    mask_weight=0.25,
    anchor_weight=0.40,
    align_weight=0.20,
    aux_fast_weight=0.25,
):
    scores = out["score"][:, 0]
    peak_scores = out["peak_score"]
    clip_scores = out["clip_score"]
    labels = batch["labels"][:, 0]
    has_valid = out["has_valid"][:, 0]
    y = labels.clamp_min(0)
    vis_known = (labels >= 0) & has_valid

    # 1. Label-smoothed video + peak + clip detection BCE
    det_main = mean_valid(_smoothed_bce(scores, y, eps=0.02), vis_known)
    det_peak = mean_valid(_smoothed_bce(peak_scores, y, eps=0.02), vis_known)
    det_clip = mean_valid(_smoothed_bce(clip_scores, y, eps=0.02), vis_known)
    det_loss = 0.65 * det_main + 0.20 * det_peak + 0.15 * det_clip

    # 2. Auxiliary 20 Hz fast-stream supervision (guarantees mouth stream never goes dormant)
    fast_known = (labels >= 0) & out["fast_has_valid"]
    aux_det = mean_valid(_smoothed_bce(out["fast_score"], y, eps=0.02), fast_known)
    aux_evt = _event_loss(out["fast_logits"], batch["event"][:, 0], out["fast_valid"])
    aux_fast = aux_det + 0.50 * aux_evt

    # 3. Paired margin ranking (edited view must outscore matched original view)
    changed = (labels[0::2] == 0) & (labels[1::2] == 1) & has_valid[0::2] & has_valid[1::2]
    rank = mean_valid(F.relu(1.2 - (scores[1::2] - scores[0::2])), changed)

    # 4. All-corpora event classification + per-event DIoU strictly on localized intervals
    ev_gt = batch["event"][:, 0]
    event = _event_loss(out["logits"][:, 0], ev_gt, out["valid"][:, 0])

    bx, bt = out["bounds"][:, 0], batch["bounds"][:, 0]
    has_loc = batch.get("has_local_bounds")
    if has_loc is None:
        loc_clip = torch.ones_like(labels, dtype=torch.bool)
    else:
        loc_clip = has_loc > 0.5
    pos_bins = (ev_gt > 0.5) & out["valid"][:, 0] & loc_clip[:, None]
    overlap = torch.minimum(bx, bt).sum(-1)
    union = torch.maximum(bx, bt).sum(-1).clamp_min(1e-5)
    centers = (bx[..., 1] - bx[..., 0] - bt[..., 1] + bt[..., 0]) / 2.0
    diou_bin = 1.0 - overlap / union + (centers / union).square()
    # Per-clip/event averaging prevents long intervals from dominating short 0.25-0.40s edits!
    clip_pos_counts = pos_bins.sum(dim=1)
    has_pos_clip = clip_pos_counts > 0
    if has_pos_clip.any():
        clip_diou = (diou_bin * pos_bins.float()).sum(dim=1) / clip_pos_counts.clamp_min(1).float()
        diou = clip_diou[has_pos_clip].mean()
    else:
        diou = scores.new_zeros(())

    # 5. Spatial mask supervision: exact SBV/genuine masks + weak region-MIL on real fakes
    pm_gt = batch["patch_mask"]  # (B, 16, G, G); -1 = unannotated real fake
    pm_known = pm_gt >= 0
    pm_logits = out["mask_logits"].float()
    mask_loss = scores.new_zeros(())
    if pm_known.any():
        pm_y = pm_gt.clamp_min(0)
        pm_bce = mean_valid(F.binary_cross_entropy_with_logits(pm_logits, pm_y, reduction="none"), pm_known)
        pm_prob = torch.sigmoid(pm_logits) * pm_known.float()
        pm_t = pm_y * pm_known.float()
        inter = (pm_prob * pm_t).sum(dim=(1, 2, 3))
        denom = pm_prob.sum(dim=(1, 2, 3)) + pm_t.sum(dim=(1, 2, 3))
        has_pos_mask = pm_t.sum(dim=(1, 2, 3)) > 0.5
        dice = mean_valid(1.0 - (2.0 * inter + 1.0) / (denom + 1.0), has_pos_mask)
        mask_loss = pm_bce + 0.5 * dice

    # Weak spatial regularization on unmasked real fakes: outside-face ref=0, top face > ring
    unmasked_fake = (labels == 1) & (~pm_known.any(dim=(1, 2, 3))) & has_valid
    if unmasked_fake.any():
        ml_flat = pm_logits.flatten(2)  # (B, T, P)
        ref_m = out["ref_mask"] & out["context_mask"].unsqueeze(-1)
        face_m = out["face_mask"] & out["context_mask"].unsqueeze(-1)
        bg_sel = ref_m & unmasked_fake[:, None, None]
        bg_zero = mean_valid(F.binary_cross_entropy_with_logits(ml_flat, torch.zeros_like(ml_flat), reduction="none"), bg_sel)
        mp_flat = torch.sigmoid(ml_flat)
        mil_terms = []
        for bi in torch.nonzero(unmasked_fake, as_tuple=False).flatten():
            fm = face_m[bi]
            rm = ref_m[bi]
            if fm.sum() >= 8 and rm.sum() >= 8:
                f_vals = mp_flat[bi][fm]
                k_f = max(1, int(round(0.15 * f_vals.numel())))
                top_f = torch.topk(f_vals, k=k_f).values.mean()
                mean_r = mp_flat[bi][rm].mean()
                mil_terms.append(F.relu(0.35 - (top_f - mean_r)))
        mil_sep = torch.stack(mil_terms).mean() if mil_terms else scores.new_zeros(())
        mask_loss = mask_loss + 0.25 * (bg_zero + mil_sep)

    # 6. Restored Supervised Authenticity Anchor Loss (prevents alpha inversion!)
    anc_logits = out["alpha_logits"].float()  # (B, T, P)
    anc_probs = out["alpha"].float()
    ctx_m = out["context_mask"]
    pm_flat = pm_gt.flatten(2)
    anc_terms = []
    # Exact pristine target (1 - patch_mask) wherever patch_mask is known (genuine + SBV)
    exact_anc = (pm_flat >= 0) & ctx_m.unsqueeze(-1)
    if exact_anc.any():
        gt_pristine = 1.0 - pm_flat.clamp(0.0, 1.0)
        anc_terms.append(mean_valid(
            F.binary_cross_entropy_with_logits(anc_logits, gt_pristine, reduction="none"),
            exact_anc,
        ))
    # On unmasked real fakes: outside-face `ref` patches are pristine (1.0), and top host > bottom face
    if unmasked_fake.any():
        ref_uf = out["ref_mask"] & ctx_m.unsqueeze(-1) & unmasked_fake[:, None, None]
        if ref_uf.any():
            anc_terms.append(mean_valid(
                F.binary_cross_entropy_with_logits(anc_logits, torch.ones_like(anc_logits), reduction="none"),
                ref_uf,
            ))
        for bi in torch.nonzero(unmasked_fake, as_tuple=False).flatten():
            fm = out["face_mask"][bi] & ctx_m[bi].unsqueeze(-1)
            rm = out["ref_mask"][bi] & ctx_m[bi].unsqueeze(-1)
            if fm.sum() >= 8 and rm.sum() >= 8:
                r_mean = anc_probs[bi][rm].mean()
                f_vals = anc_probs[bi][fm]
                k_b = max(1, int(round(0.15 * f_vals.numel())))
                f_bot = torch.topk(f_vals, k=k_b, largest=False).values.mean()
                anc_terms.append(F.relu(0.80 - r_mean) + F.relu(0.45 - (r_mean - f_bot)))
    anchor_loss = torch.stack(anc_terms).mean() if anc_terms else scores.new_zeros(())

    # 7. Restored Pristine Foreground-to-Host Alignment Loss (suppresses OOD genuine spikes!)
    clean_v = (labels == 0) & has_valid
    if clean_v.any():
        cm_clean = (ctx_m & clean_v[:, None]).unsqueeze(-1).unsqueeze(-1).float()
        denom_c = cm_clean.sum().clamp_min(1.0) * out["h_sp_diff"].shape[2] * out["h_sp_diff"].shape[3]
        align_sp = (out["h_sp_diff"].float().square() * cm_clean).sum() / denom_c
        align_tm = (out["h_tm_diff"].float().square() * cm_clean).sum() / denom_c
        align_sem = (out["h_sem"].float().square() * cm_clean).sum() / denom_c
        host_align = align_sp + align_tm + 1.5 * align_sem
    else:
        host_align = scores.new_zeros(())

    # 8. Dual-head genuine de-polarization + upper-tail clamp (applied to BOTH score & peak_score)
    cid = batch.get("corpus_id")
    pol_main = _genuine_pol_loss(scores, cid, clean_v)
    pol_peak = _genuine_pol_loss(peak_scores, cid, clean_v)
    pol = 0.65 * pol_main + 0.35 * pol_peak

    # 9. Paired reliability supervision on aligned pairs
    support = out["support"][0::2] & out["support"][1::2]
    drift = (batch["track"][::2, :, :2] - batch["track"][1::2, :, :2]).norm(dim=-1)
    ref_mask = support & (drift < 20.0)
    qstar = ref.target(out["h"])
    ref_edit = mean_valid(F.smooth_l1_loss(out["q"][1::2], qstar, reduction="none", beta=0.1), ref_mask)
    ref_orig = mean_valid(F.smooth_l1_loss(out["q"][0::2], qstar, reduction="none", beta=0.1), ref_mask)
    reference = 0.5 * (ref_edit + ref_orig)

    loss = (
        det_loss
        + aux_fast_weight * aux_fast
        + 0.65 * event
        + 0.60 * diou
        + rank_weight * rank
        + mask_weight * mask_loss
        + anchor_weight * anchor_loss
        + align_weight * host_align
        + pol_weight * pol
    )
    if ref.mode == "paired":
        loss = loss + 0.10 * reference

    parts = torch.stack([
        det_loss, aux_fast, event, diou, rank, mask_loss, anchor_loss, host_align, pol, reference
    ]).detach()
    return loss, parts
