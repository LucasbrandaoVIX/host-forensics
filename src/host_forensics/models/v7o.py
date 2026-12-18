"""HoST v7o (OmniHost) visual-only architecture:
A clean, single-backbone, mask-free spatio-temporal detector and localizer.

Pipeline (5 unified stages):
  1. Native 12 Hz AnyRes frames (Global + 1:1 Native tiles, zero face-detector lock-in)
  2. OmniBackbone: DINOv3-ViT-L/16 + GenD LayerNorm tuning (0.03%) + Effort/DINOv3-IML
     Orthogonal SVD-LoRA (QKV across blocks 4..23) -> L2-normalized hyperspherical patch tokens
  3. SelfConsistencyBlock: parameter-free spatial/temporal/frame-step residuals on the unit
     hypersphere + 2-layer Factorized Spatio-Temporal Transformer (FlashAttention SDPA)
  4. Unified Dual Readout:
     - SpatialMaskDecoder (shallow Conv2d, DINOv3-IML): dense manipulation mask (WHERE)
     - ActionFormerPyramidHead (4-level temporal pyramid + GenD cosine prototypes):
       multi-scale intervals (WHEN) + geometrically bounded Real/Manipulated score
  5. Clean 4-Loss Objective: GenD Hyperspherical (BCE + Alignment + Uniformity),
     Spatial Mask (BCE + Dice + MIL), ActionFormer Temporal (Focal + DIoU), Paired Cosine Ranking.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from torch.utils.checkpoint import checkpoint as grad_ckpt

from host_forensics.data.v7o import CLIP_DUR, FPS, IMG_SIZE, PATCH_GRID, PATCH_SIZE, T_FRAMES
from host_forensics.models.v5 import (
    TAP_LAYERS,
    VISION_ENCODER,
    VISUAL_ENCODERS,
    decide_tracks,
    encoder,
    fit_calibration,
    mean_valid,
)
from host_forensics.models.v6 import OrthogonalSVDLoRA, _discover_vision_layers


def _topk_valid_mean(logits: torch.Tensor, valid: torch.Tensor, k: int = 4) -> torch.Tensor:
    """Duration-invariant mean of top-k valid temporal bins (k=4 -> 0.33 s at 12 Hz)."""
    masked = logits.float().masked_fill(~valid, -1e4)
    n_valid = valid.sum(dim=1)
    k_eff = min(k, logits.shape[1])
    top_vals = torch.topk(masked, k=k_eff, dim=1).values
    ranks = torch.arange(k_eff, device=logits.device)[None, :]
    keep = ranks < n_valid[:, None]
    denom = keep.sum(dim=1).clamp_min(1).float()
    return (top_vals * keep.float()).sum(dim=1) / denom


def _inject_v7o_lora(vision: nn.Module, lora_rank: int, lora_start_block: int, principal_rank: int):
    """Inject Orthogonal SVD-LoRA on QKV projections from lora_start_block..23."""
    if lora_rank <= 0:
        return
    layers = _discover_vision_layers(vision)
    start = max(0, min(lora_start_block, len(layers)))
    for i in range(start, len(layers)):
        attn = layers[i].attention
        for pname in ("q_proj", "k_proj", "v_proj"):
            orig = getattr(attn, pname, None)
            if isinstance(orig, nn.Linear):
                setattr(
                    attn,
                    pname,
                    OrthogonalSVDLoRA(
                        orig,
                        rank=lora_rank,
                        principal_rank=principal_rank,
                        alpha=float(2 * lora_rank),
                    ),
                )


def _unlock_layernorms(vision: nn.Module):
    """GenD-style LayerNorm tuning (~0.03% of backbone params)."""
    for mod in vision.modules():
        if isinstance(mod, nn.LayerNorm):
            for p in mod.parameters():
                p.requires_grad_(True)


class OmniBackbone(nn.Module):
    """Single adapted DINOv3-ViT-L/16 backbone outputting L2-normalized hyperspherical patch tokens."""

    def __init__(
        self,
        vision_chunk: int = 48,
        lora_rank: int = 8,
        lora_start_block: int = 4,
        principal_rank: int = 256,
        tune_layernorm: bool = True,
        grad_checkpoint: bool = True,
        vision_model=None,
    ):
        super().__init__()
        self.vision = vision_model if vision_model is not None else encoder(VISION_ENCODER)
        self.vision.requires_grad_(False).eval()
        self.vision_chunk = int(vision_chunk)
        self.lora_rank = int(lora_rank)
        self.tune_layernorm = bool(tune_layernorm)
        self.grad_checkpoint = bool(grad_checkpoint)

        if self.tune_layernorm:
            _unlock_layernorms(self.vision)
        _inject_v7o_lora(
            self.vision,
            lora_rank=self.lora_rank,
            lora_start_block=lora_start_block,
            principal_rank=principal_rank,
        )

        self.depth_weights = nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _forward_chunk(self, chunk: torch.Tensor, w_d: torch.Tensor, n_patches: int) -> torch.Tensor:
        out = self.vision(chunk, output_hidden_states=True)
        fused = None
        for i, idx in enumerate(TAP_LAYERS):
            h = (
                out.last_hidden_state[:, -n_patches:]
                if idx == 24
                else F.layer_norm(out.hidden_states[idx][:, -n_patches:], (1024,))
            )
            term = h * w_d[i]
            fused = term if fused is None else (fused + term)
        return F.normalize(fused.float(), p=2, dim=-1).to(fused.dtype)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, T, 3, H, W) float in [0, 1] -> L2-normalized (B, T, P, 1024)."""
        has_trainable = self.lora_rank > 0 or self.tune_layernorm
        grad_ctx = torch.enable_grad() if (has_trainable and self.training) else torch.no_grad()
        with grad_ctx:
            b, t, _, h_in, w_in = frames.shape
            n_patches = (h_in // PATCH_SIZE) * (w_in // PATCH_SIZE)
            x = (frames.flatten(0, 1) - self.mean) / self.std
            w_d = self.depth_weights.softmax(0)
            feats = []
            use_ckpt = self.grad_checkpoint and self.training and has_trainable
            for chunk in x.split(self.vision_chunk):
                if use_ckpt:
                    fused = grad_ckpt(self._forward_chunk, chunk, w_d, n_patches, use_reentrant=False)
                else:
                    fused = self._forward_chunk(chunk, w_d, n_patches)
                feats.append(fused)
            return torch.cat(feats, dim=0).view(b, t, n_patches, 1024)


class _PreLNTransformerBlock(nn.Module):
    """Clean Pre-LN Transformer block using FlashAttention-backed scaled_dot_product_attention."""

    def __init__(self, width: int, nhead: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = width // nhead
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor | None = None) -> torch.Tensor:
        """x: (N, L, W), key_valid: (N, L) bool (True = valid token)."""
        n, l, w = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(n, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn_mask = None
        if key_valid is not None:
            # Guard against all-False rows so SDPA never returns NaN
            safe_valid = key_valid | (~key_valid.any(dim=1, keepdim=True))
            attn_mask = safe_valid[:, None, None, :]  # (N, 1, 1, L) bool mask for SDPA

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(n, l, w)
        x = x + self.drop(self.proj(y))
        x = x + self.mlp(self.norm2(x))
        return x


class SelfConsistencyBlock(nn.Module):
    """Mask-free spatio-temporal self-consistency residuals on the unit hypersphere + 2-layer Factorized ST-Transformer."""

    def __init__(self, in_dim: int = 1024, width: int = 256, n_patches: int = 400, n_frames: int = T_FRAMES, depth: int = 2):
        super().__init__()
        self.width = width
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim * 4, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.pos_sp = nn.Parameter(torch.randn(1, n_patches, width) * 0.02)
        self.pos_tm = nn.Parameter(torch.randn(1, n_frames, width) * 0.02)
        self.spatial_blocks = nn.ModuleList([_PreLNTransformerBlock(width, nhead=4) for _ in range(depth)])
        self.temporal_blocks = nn.ModuleList([_PreLNTransformerBlock(width, nhead=4) for _ in range(depth)])

    def forward(self, z_hat: torch.Tensor, valid_t: torch.Tensor, valid_sp: torch.Tensor) -> torch.Tensor:
        """z_hat: (B, T, P, D) L2-normalized, valid_t: (B, T) bool, valid_sp: (B, P) bool -> (B, T, P, W)."""
        b, t, p, _ = z_hat.shape
        z = z_hat.float()
        vsp = valid_sp[:, None, :, None]  # (B, 1, P, 1)
        vt = valid_t[:, :, None, None]    # (B, T, 1, 1)

        # 1. Spatial host deviation (parameter-free median over valid non-padded patches)
        z_sp_m = z.masked_fill(~vsp, float("nan"))
        mu_sp = z_sp_m.nanmedian(dim=2, keepdim=True).values.nan_to_num(0.0)
        delta_sp = (z - mu_sp) * vsp.float()

        # 2. Temporal host deviation (parameter-free per-patch median over valid frames)
        z_tm_m = z.masked_fill(~vt, float("nan"))
        mu_tm = z_tm_m.nanmedian(dim=1, keepdim=True).values.nan_to_num(0.0)
        has_tm = (valid_t.sum(dim=1) >= 3)[:, None, None, None].float()
        delta_tm = (z - mu_tm) * has_tm * vt.float()

        # 3. Instantaneous frame-step jump (TFCU CVPR 2025: exposes edit entry/exit boundaries & flicker)
        z_prev = torch.cat([z[:, :1], z[:, :-1]], dim=1)
        step_ok = torch.cat([torch.zeros_like(valid_t[:, :1]), valid_t[:, :-1] & valid_t[:, 1:]], dim=1)
        delta_step = (z - z_prev) * step_ok[:, :, None, None].float()

        x = torch.cat([z, delta_sp, delta_tm, delta_step], dim=-1).to(z_hat.dtype)
        h = self.in_proj(x) * (vsp & vt).to(z_hat.dtype)

        # Interpolate 2D spatial PE if resolution ever changes
        pe_sp = self.pos_sp
        if pe_sp.shape[1] != p:
            s_src = int(round(math.sqrt(pe_sp.shape[1])))
            s_dst = int(round(math.sqrt(p)))
            pe_sp = F.interpolate(
                pe_sp.transpose(1, 2).view(1, self.width, s_src, s_src),
                size=(s_dst, s_dst),
                mode="bilinear",
                align_corners=False,
            ).flatten(2).transpose(1, 2)
        pe_tm = self.pos_tm[:, :t]

        sp_mask = valid_sp[:, None, :].expand(b, t, p).reshape(b * t, p)
        tm_mask = valid_t[:, None, :].expand(b, p, t).reshape(b * p, t)

        for idx, (sp_blk, tm_blk) in enumerate(zip(self.spatial_blocks, self.temporal_blocks)):
            hs = h.reshape(b * t, p, self.width)
            if idx == 0:
                hs = hs + pe_sp.to(hs.dtype)
            hs = sp_blk(hs, key_valid=sp_mask).view(b, t, p, self.width)

            ht = hs.transpose(1, 2).reshape(b * p, t, self.width)
            if idx == 0:
                ht = ht + pe_tm.to(ht.dtype)
            ht = tm_blk(ht, key_valid=tm_mask).view(b, p, t, self.width).transpose(1, 2)
            h = ht * (vsp & vt).to(ht.dtype)

        return h


class SpatialMaskDecoder(nn.Module):
    """Shallow Conv2d spatial readout (DINOv3-IML style) producing dense patch manipulation logits."""

    def __init__(self, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, width // 2),
            nn.GELU(),
            nn.Conv2d(width // 2, 1, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: (B, T, P, W) -> mask_logits: (B, T, G, G)."""
        b, t, p, w = feat.shape
        g = int(round(math.sqrt(p)))
        x = feat.reshape(b * t, g, g, w).permute(0, 3, 1, 2).contiguous()
        return self.net(x).view(b, t, g, g)


class _PyramidLevelBlock(nn.Module):
    """Single ActionFormer temporal pyramid level: Depthwise Conv1d + Pre-LN Self-Attention."""

    def __init__(self, width: int = 256, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dwconv = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1, groups=width, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=1),
        )
        self.attn = _PreLNTransformerBlock(width, nhead=nhead, mlp_ratio=2.0, dropout=dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x: (B, W, L), valid: (B, L) bool -> (B, W, L)."""
        vf = valid[:, None, :].to(x.dtype)
        x = (x + self.dwconv(x * vf)) * vf
        y = self.attn(x.transpose(1, 2), key_valid=valid).transpose(1, 2)
        return y * vf


class ActionFormerPyramidHead(nn.Module):
    """Unified 4-level ActionFormer temporal localizer + GenD hyperspherical cosine detector."""

    # Strides in 12 Hz bins -> durations covered: L0 (0-0.6s), L1 (0.4-1.2s), L2 (0.9-2.4s), L3 (1.8-4.5s)
    LEVEL_STRIDES = (1, 2, 4, 8)
    LEVEL_RANGES = ((0.0, 0.65), (0.40, 1.30), (0.95, 2.50), (1.80, 4.50))

    def __init__(self, width: int = 256, n_frames: int = T_FRAMES):
        super().__init__()
        self.width = width
        self.n_frames = n_frames
        self.frame_proj = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.downsamples = nn.ModuleList([
            nn.Conv1d(width, width, kernel_size=3, stride=2, padding=1)
            for _ in range(len(self.LEVEL_STRIDES) - 1)
        ])
        self.blocks = nn.ModuleList([_PyramidLevelBlock(width, nhead=4) for _ in self.LEVEL_STRIDES])

        # Shared anchor-free temporal localization head across all pyramid levels
        self.loc_head = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv1d(width, 3, kernel_size=1),
        )

        # GenD hyperspherical cosine detection head
        self.glob_attn = nn.Conv1d(width, 1, kernel_size=1)
        self.cls_proj = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        # Two learnable unit-norm prototypes: [0]=Real, [1]=Manipulated
        proto = torch.randn(2, width)
        proto[1] = -proto[0]
        self.prototypes = nn.Parameter(F.normalize(proto, p=2, dim=-1))
        # Learned cosine logit scale bounded smoothly in [1.0, 12.0]
        self.scale_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, feat: torch.Tensor, mask_logits: torch.Tensor, valid_t: torch.Tensor, valid_sp: torch.Tensor):
        """feat: (B, T, P, W), mask_logits: (B, T, G, G), valid_t: (B, T), valid_sp: (B, P)."""
        b, t, p, w = feat.shape
        vsp = valid_sp[:, None, :]  # (B, 1, P)

        # Mask-guided spatial anomaly pooling + global spatial mean pooling
        ml_flat = mask_logits.detach().flatten(2).float().masked_fill(~vsp, -1e4)
        anom_w = torch.softmax(ml_flat / 0.7, dim=-1).to(feat.dtype)
        anom_pool = torch.einsum("btp,btpw->btw", anom_w, feat)

        vsp_f = vsp.to(feat.dtype)
        mean_pool = (feat * vsp_f.unsqueeze(-1)).sum(dim=2) / vsp_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        h = self.frame_proj(torch.cat([anom_pool, mean_pool], dim=-1)).transpose(1, 2)  # (B, W, T)

        pyr_feats, pyr_valids, pyr_logits, pyr_bounds, pyr_centers, pyr_ranges = [], [], [], [], [], []
        cur_h, cur_v = h, valid_t

        for li, stride in enumerate(self.LEVEL_STRIDES):
            if li > 0:
                cur_h = self.downsamples[li - 1](cur_h * cur_v[:, None].to(cur_h.dtype))
                cur_v = F.max_pool1d(cur_v[:, None].float(), kernel_size=2, stride=2)[:, 0] > 0.5
            cur_h = self.blocks[li](cur_h, cur_v)
            pyr_feats.append(cur_h)
            pyr_valids.append(cur_v)

            y = self.loc_head(cur_h).float()  # (B, 3, L_i)
            l_i = y.shape[-1]
            stride_sec = float(stride) / float(FPS)
            ev_l = y[:, 0].masked_fill(~cur_v, -1e4)
            # Boundary offsets in seconds scaled naturally by pyramid level stride
            offs = F.softplus(y[:, 1:].transpose(1, 2)) * (stride_sec * 4.0)
            centers = (torch.arange(l_i, device=h.device, dtype=torch.float32) + 0.5) * stride_sec
            lo_r, hi_r = self.LEVEL_RANGES[li]
            ranges = torch.tensor([[lo_r, hi_r]], device=h.device, dtype=torch.float32).expand(l_i, -1)

            pyr_logits.append(ev_l)
            pyr_bounds.append(offs)
            pyr_centers.append(centers)
            pyr_ranges.append(ranges)

        all_logits = torch.cat(pyr_logits, dim=1)       # (B, 90)
        all_bounds = torch.cat(pyr_bounds, dim=1)       # (B, 90, 2)
        all_valid = torch.cat(pyr_valids, dim=1)        # (B, 90)
        all_centers = torch.cat(pyr_centers, dim=0)     # (90,)
        all_ranges = torch.cat(pyr_ranges, dim=0)       # (90, 2)

        # Hyperspherical clip embedding combining top-4 peak bins (L0) + attention-pooled pyramid (L0+L1)
        h0, l0, v0 = pyr_feats[0], pyr_logits[0], pyr_valids[0]
        k_top = min(4, h0.shape[-1])
        top_idx = torch.topk(l0.detach(), k=k_top, dim=1).indices
        h_top = torch.gather(h0, 2, top_idx[:, None, :].expand(-1, w, -1))
        top_v = torch.gather(v0, 1, top_idx).float()
        e_peak = (h_top * top_v[:, None, :].to(h0.dtype)).sum(-1) / top_v.sum(1, keepdim=True).clamp_min(1.0).to(h0.dtype)
        e_peak = F.normalize(e_peak.float(), p=2, dim=-1).to(h0.dtype)

        h_cat = torch.cat([pyr_feats[0], pyr_feats[1]], dim=-1)
        v_cat = torch.cat([pyr_valids[0], pyr_valids[1]], dim=1)
        a_logits = self.glob_attn(h_cat).squeeze(1).float().masked_fill(~v_cat, -1e4)
        a_w = torch.softmax(a_logits, dim=1).to(h_cat.dtype)
        e_glob = torch.einsum("bl,bwl->bw", a_w, h_cat)
        e_glob = F.normalize(e_glob.float(), p=2, dim=-1).to(h_cat.dtype)

        emb = F.normalize(self.cls_proj(torch.cat([e_peak, e_glob], dim=-1)).float(), p=2, dim=-1)
        p_norm = F.normalize(self.prototypes.float(), p=2, dim=-1)
        cos_real = (emb * p_norm[0]).sum(dim=-1)
        cos_fake = (emb * p_norm[1]).sum(dim=-1)
        cos_diff = cos_fake - cos_real  # Strictly bounded in [-2, +2]!

        scale = 1.0 + 11.0 * torch.sigmoid(self.scale_logit.float())
        cos_score = scale * cos_diff

        peak_raw = _topk_valid_mean(l0, v0, k=4)
        peak_score = 8.0 * torch.tanh(peak_raw / 8.0)

        has_valid = valid_t.any(dim=1)
        fused_score = 0.70 * cos_score + 0.30 * peak_score
        score = torch.where(has_valid, fused_score, torch.full_like(fused_score, -1e4))

        return dict(
            score=score,
            cos_score=cos_score,
            cos_diff=cos_diff,
            peak_score=peak_score,
            embedding=emb,
            pyr_logits=all_logits,
            pyr_bounds=all_bounds,
            pyr_valid=all_valid,
            pyr_centers=all_centers,
            pyr_ranges=all_ranges,
            l0_logits=l0,
            l0_valid=v0,
            has_valid=has_valid,
        )


class OmniHostV7o(nn.Module):
    """HoST v7o (OmniHost): Unified Single-Backbone Spatio-Temporal Manipulation Detector & Localizer."""

    def __init__(
        self,
        width: int = 256,
        img_size: int = IMG_SIZE,
        n_frames: int = T_FRAMES,
        vision_chunk: int = 48,
        lora_rank: int = 8,
        lora_start_block: int = 4,
        principal_rank: int = 256,
        tune_layernorm: bool = True,
        grad_checkpoint: bool = True,
        vision_model=None,
    ):
        super().__init__()
        self.visual_only = True
        self.width = int(width)
        self.img_size = int(img_size)
        self.n_frames = int(n_frames)
        self.patch_grid = self.img_size // PATCH_SIZE
        self.n_patches = self.patch_grid * self.patch_grid
        self.lora_rank = int(lora_rank)
        self.lora_start_block = int(lora_start_block)
        self.principal_rank = int(principal_rank)
        self.tune_layernorm = bool(tune_layernorm)

        self.backbone = OmniBackbone(
            vision_chunk=vision_chunk,
            lora_rank=lora_rank,
            lora_start_block=lora_start_block,
            principal_rank=principal_rank,
            tune_layernorm=tune_layernorm,
            grad_checkpoint=grad_checkpoint,
            vision_model=vision_model,
        )
        self.consistency = SelfConsistencyBlock(
            in_dim=1024,
            width=width,
            n_patches=self.n_patches,
            n_frames=n_frames,
            depth=2,
        )
        self.mask_decoder = SpatialMaskDecoder(width=width)
        self.head = ActionFormerPyramidHead(width=width, n_frames=n_frames)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen backbone deterministic (dropout off) while keeping LoRA + LayerNorm trainable
        self.backbone.vision.eval()
        self.backbone.training = mode
        for m in self.backbone.vision.modules():
            if isinstance(m, OrthogonalSVDLoRA):
                m.train(mode)
        return self

    def trainable_state_dict(self) -> dict:
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if (k in trainable_names) or (not k.startswith("backbone.vision."))}

    def load_trainable_state_dict(self, weights: dict):
        expected_keys = set(self.trainable_state_dict().keys())
        remapped = {}
        for k, v in weights.items():
            if k not in expected_keys:
                if k.startswith("backbone.vision.layer."):
                    alt = "backbone.vision.model." + k[len("backbone.vision."):]
                    if alt in expected_keys:
                        k = alt
                elif k.startswith("backbone.vision.model.layer."):
                    alt = "backbone.vision." + k[len("backbone.vision.model."):]
                    if alt in expected_keys:
                        k = alt
            remapped[k] = v
        missing, extra = self.load_state_dict(remapped, strict=False)
        bad_missing = [k for k in missing if k in expected_keys]
        if extra or bad_missing:
            raise ValueError(f"Incompatible v7o checkpoint: extra={extra[:5]}, missing={bad_missing[:5]}")

    def forward(self, batch: dict) -> dict:
        frames = batch["frames"].permute(0, 1, 4, 2, 3).float() / 255.0
        valid_t = batch["valid_t"].bool()
        valid_sp = batch["valid_sp"].bool().flatten(1)  # (B, P)

        z_hat = self.backbone(frames)  # (B, T, P, 1024)
        feat = self.consistency(z_hat, valid_t, valid_sp)  # (B, T, P, W)
        mask_logits = self.mask_decoder(feat)  # (B, T, G, G)
        head_out = self.head(feat, mask_logits, valid_t, valid_sp)
        head_out["mask_logits"] = mask_logits
        return head_out


# ---------------------------------------------------------------------------
# Clean 4-Loss Objective (GenD Hyperspherical + Spatial Mask + ActionFormer + Pair Rank)
# ---------------------------------------------------------------------------

def _smoothed_bce(logits: torch.Tensor, targets: torch.Tensor, eps: float = 0.02) -> torch.Tensor:
    y_s = targets * (1.0 - eps) + 0.5 * eps
    return F.binary_cross_entropy_with_logits(logits.float(), y_s.float(), reduction="none")


def _hyperspherical_regularization(emb: torch.Tensor, labels: torch.Tensor, corpus_id: torch.Tensor | None):
    """GenD Alignment (compact genuine hypersphere cluster across corpora) + Uniformity (anti-collapse)."""
    real_m = labels == 0
    align = emb.new_zeros(())
    if real_m.sum() >= 2:
        e_real = emb[real_m]
        mu_real = F.normalize(e_real.mean(dim=0, keepdim=True), p=2, dim=-1).detach()
        align = (1.0 - (e_real * mu_real).sum(dim=-1)).mean()
        if corpus_id is not None:
            c_real = corpus_id[real_m]
            c_shifts = []
            for u in torch.unique(c_real):
                mu_u = F.normalize(e_real[c_real == u].mean(dim=0, keepdim=True), p=2, dim=-1)
                c_shifts.append((1.0 - (mu_u * mu_real).sum()).squeeze())
            if len(c_shifts) >= 2:
                align = align + 0.5 * torch.stack(c_shifts).mean()

    unif = emb.new_zeros(())
    if emb.shape[0] >= 4:
        sq_dist = torch.pdist(emb, p=2).square()
        unif = torch.log(torch.exp(-2.0 * sq_dist).mean().clamp_min(1e-6))
    return align, unif


def _assign_actionformer_targets(
    intervals: torch.Tensor,
    n_intervals: torch.Tensor,
    has_local: torch.Tensor,
    labels: torch.Tensor,
    centers: torch.Tensor,
    ranges: torch.Tensor,
    pyr_valid: torch.Tensor,
):
    """Assign multi-scale ActionFormer classification & [d_left, d_right] targets to all 90 pyramid anchors."""
    b, n_anc = pyr_valid.shape
    device = pyr_valid.device
    ev_target = torch.full((b, n_anc), -1.0, device=device, dtype=torch.float32)
    off_target = torch.zeros((b, n_anc, 2), device=device, dtype=torch.float32)
    reg_mask = torch.zeros((b, n_anc), device=device, dtype=torch.bool)

    for bi in range(b):
        lbl = float(labels[bi].item())
        if lbl == 0.0:
            ev_target[bi] = 0.0
            continue
        if lbl < 0.5:
            continue
        if float(has_local[bi].item()) > 0.5 and int(n_intervals[bi].item()) > 0:
            ev_target[bi] = 0.0
            n_iv = int(n_intervals[bi].item())
            best_dur = torch.full((n_anc,), 1e9, device=device)
            for k in range(n_iv):
                a = float(intervals[bi, k, 0].item())
                end = float(intervals[bi, k, 1].item())
                dur = end - a
                if dur <= 1e-3:
                    continue
                inside = (centers >= a) & (centers <= end) & pyr_valid[bi]
                in_range = inside & (dur >= ranges[:, 0]) & (dur <= ranges[:, 1])
                # Fallback if interval slightly falls between range bins or is very tiny
                if not in_range.any():
                    in_range = inside
                if not in_range.any():
                    nearest = torch.argmin((centers - 0.5 * (a + end)).abs())
                    if pyr_valid[bi, nearest]:
                        in_range = torch.zeros_like(inside)
                        in_range[nearest] = True
                take = in_range & (dur < best_dur)
                if take.any():
                    ev_target[bi, take] = 1.0
                    off_target[bi, take, 0] = (centers[take] - a).clamp_min(0.0)
                    off_target[bi, take, 1] = (end - centers[take]).clamp_min(0.0)
                    reg_mask[bi, take] = True
                    best_dur[take] = dur
        else:
            # Full-clip untimed fake: supervise event=1 on L3 (coarsest scale) only, no boundary DIoU
            # (keeps fine scales clean for sharp short-interval localization!)
            ev_target[bi, -6:] = 1.0

    return ev_target, off_target, reg_mask


def _focal_event_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    known = (target >= 0.0) & valid
    if not known.any():
        return logits.new_zeros(())
    gt = target.clamp_min(0.0).float()
    ce = F.binary_cross_entropy_with_logits(logits.float(), gt, reduction="none")
    pt = torch.exp(-ce)
    alpha_t = 0.75 * gt + 0.25 * (1.0 - gt)
    focal = alpha_t * (1.0 - pt).square() * ce
    bal_bce = alpha_t * ce
    return mean_valid(0.60 * focal + 0.40 * bal_bce, known)


def objective_v7o(
    out: dict,
    batch: dict,
    spatial_weight: float = 0.40,
    temporal_weight: float = 0.70,
    pair_weight: float = 0.35,
):
    """Clean 4-loss objective for OmniHost v7o:
      1. L_cls      : GenD Hyperspherical detection BCE + Genuine Alignment + Uniformity
      2. L_spatial  : Dense spatial mask BCE + Dice (exact) + weak MIL (unmasked fakes)
      3. L_temporal : ActionFormer multi-scale Focal + per-clip DIoU
      4. L_pair     : Paired same-source cosine margin ranking
    """
    labels = batch["label"].float()
    has_valid = out["has_valid"]
    known = (labels >= 0.0) & has_valid
    y = labels.clamp_min(0.0)

    # 1. GenD Hyperspherical Detection + Alignment & Uniformity
    det_cos = mean_valid(_smoothed_bce(out["cos_score"], y, eps=0.02), known)
    det_peak = mean_valid(_smoothed_bce(out["peak_score"], y, eps=0.02), known)
    align, unif = _hyperspherical_regularization(out["embedding"][known], y[known], batch.get("corpus_id")[known] if batch.get("corpus_id") is not None else None)
    loss_cls = 0.70 * det_cos + 0.30 * det_peak + 0.25 * align + 0.05 * unif

    # 2. Spatial Mask Loss (exact BCE+Dice on genuine/SBV/ANAKIN + weak MIL on unmasked fakes)
    pm_gt = batch["patch_mask"].float()  # (B, T, G, G)
    valid_sp = batch["valid_sp"].bool()  # (B, G, G)
    valid_t = batch["valid_t"].bool()    # (B, T)
    valid_vol = valid_t[:, :, None, None] & valid_sp[:, None, :, :]
    pm_known = (pm_gt >= 0.0) & valid_vol
    ml = out["mask_logits"].float()

    loss_spatial = ml.new_zeros(())
    if pm_known.any():
        pm_y = pm_gt.clamp_min(0.0)
        pm_bce = mean_valid(F.binary_cross_entropy_with_logits(ml, pm_y, reduction="none"), pm_known)
        pm_prob = torch.sigmoid(ml) * pm_known.float()
        pm_t = pm_y * pm_known.float()
        inter = (pm_prob * pm_t).sum(dim=(1, 2, 3))
        denom = pm_prob.sum(dim=(1, 2, 3)) + pm_t.sum(dim=(1, 2, 3))
        has_pos = pm_t.sum(dim=(1, 2, 3)) > 0.5
        dice = mean_valid(1.0 - (2.0 * inter + 1.0) / (denom + 1.0), has_pos)
        loss_spatial = pm_bce + 0.5 * dice

    unmasked_fake = (labels == 1.0) & (~pm_known.any(dim=(1, 2, 3))) & has_valid
    if unmasked_fake.any():
        mil_terms = []
        for bi in torch.nonzero(unmasked_fake, as_tuple=False).flatten():
            vals = ml[bi][valid_vol[bi]]
            if vals.numel() >= 16:
                k_top = max(1, int(round(0.10 * vals.numel())))
                top_l = torch.topk(vals, k=k_top).values.mean()
                probs = torch.sigmoid(vals)
                top_p = torch.topk(probs, k=k_top).values.mean()
                mean_p = probs.mean()
                mil_terms.append(
                    F.binary_cross_entropy_with_logits(top_l, top_l.new_ones(()))
                    + F.relu(0.25 - (top_p - mean_p))
                )
        if mil_terms:
            loss_spatial = loss_spatial + 0.25 * torch.stack(mil_terms).mean()

    # 3. ActionFormer Multi-Scale Temporal Localization (Focal + per-clip DIoU)
    ev_gt, off_gt, reg_mask = _assign_actionformer_targets(
        batch["intervals"],
        batch["n_intervals"],
        batch["has_local_bounds"],
        labels,
        out["pyr_centers"],
        out["pyr_ranges"],
        out["pyr_valid"],
    )
    t_focal = _focal_event_loss(out["pyr_logits"], ev_gt, out["pyr_valid"])

    bx = out["pyr_bounds"]
    overlap = torch.minimum(bx, off_gt).sum(dim=-1)
    union = torch.maximum(bx, off_gt).sum(dim=-1).clamp_min(1e-4)
    centers_d = (bx[..., 1] - bx[..., 0] - off_gt[..., 1] + off_gt[..., 0]) / 2.0
    diou_anc = 1.0 - overlap / union + (centers_d / union).square()
    pos_counts = reg_mask.sum(dim=1)
    has_pos_clip = pos_counts > 0
    if has_pos_clip.any():
        clip_diou = (diou_anc * reg_mask.float()).sum(dim=1) / pos_counts.clamp_min(1).float()
        t_diou = clip_diou[has_pos_clip].mean()
    else:
        t_diou = ml.new_zeros(())
    loss_temporal = t_focal + 0.80 * t_diou

    # 4. Paired Same-Source Cosine Margin Ranking (in bounded cosine space [-2, +2])
    cos_d = out["cos_diff"]
    changed = (labels[0::2] == 0.0) & (labels[1::2] == 1.0) & has_valid[0::2] & has_valid[1::2]
    loss_pair = mean_valid(F.relu(0.50 - (cos_d[1::2] - cos_d[0::2])), changed)

    total = loss_cls + spatial_weight * loss_spatial + temporal_weight * loss_temporal + pair_weight * loss_pair
    parts = torch.stack([loss_cls, loss_spatial, loss_temporal, loss_pair]).detach()
    return total, parts


# ---------------------------------------------------------------------------
# ActionFormer Soft-NMS & Spatial Region Evidence Extraction (Inference)
# ---------------------------------------------------------------------------

def soft_nms_1d(proposals: list[tuple[float, float, float, float]], sigma: float = 0.50, limit: int = 5) -> list[dict]:
    """Gaussian Soft-NMS on temporal proposals [(logit, start, end, peak), ...]."""
    if not proposals:
        return []
    # Work in probability space for clean multiplicative Gaussian decay, keep original logit
    items = [
        dict(score=1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(lg))))),
             logit=float(lg), start=float(a), end=float(b), peak=float(pk))
        for lg, a, b, pk in proposals
        if b > a
    ]
    kept = []
    while items and len(kept) < limit:
        best_i = max(range(len(items)), key=lambda i: (items[i]["score"], items[i]["logit"]))
        best = items.pop(best_i)
        kept.append(dict(
            start=round(best["start"], 3),
            end=round(best["end"], 3),
            peak=round(best["peak"], 3),
            event_logit=round(best["logit"], 4),
            confidence=round(best["score"], 4),
        ))
        next_items = []
        for it in items:
            inter = max(0.0, min(best["end"], it["end"]) - max(best["start"], it["start"]))
            union = max(1e-6, max(best["end"], it["end"]) - min(best["start"], it["start"]))
            iou = inter / union
            if iou > 0.0:
                it["score"] *= math.exp(-(iou * iou) / sigma)
            if it["score"] > 1e-4:
                next_items.append(it)
        items = next_items
    return kept


def extract_spatial_regions(
    mask_logits: np.ndarray,
    valid_t: np.ndarray,
    valid_sp: np.ndarray,
    crop_box: np.ndarray,
    window_start: float,
    prob_thresh: float = 0.50,
) -> list[dict]:
    """Extract compact normalized bounding boxes [x0, y0, x1, y1] of flagged manipulated regions."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(mask_logits.astype(np.float32), -20.0, 20.0)))
    probs = probs * valid_sp[None, :, :].astype(np.float32)
    valid_frames = np.flatnonzero(valid_t)
    if len(valid_frames) == 0:
        return []

    frame_peaks = probs[valid_frames].reshape(len(valid_frames), -1).max(axis=1)
    top_k = valid_frames[np.argsort(-frame_peaks)[:3]]
    bx0, by0, bw, bh = [float(v) for v in crop_box]
    g = probs.shape[1]
    regions = []

    for fi in top_k:
        pm = probs[fi]
        max_p = float(pm.max())
        if max_p < prob_thresh:
            continue
        ys, xs = np.nonzero(pm >= prob_thresh)
        if len(xs) == 0:
            continue
        # Map patch coords [0, g] -> crop [0, 1] -> original video normalized [0, 1]
        x0 = bx0 + (float(xs.min()) / g) * bw
        y0 = by0 + (float(ys.min()) / g) * bh
        x1 = bx0 + (float(xs.max() + 1) / g) * bw
        y1 = by0 + (float(ys.max() + 1) / g) * bh
        regions.append(dict(
            time_sec=round(window_start + (int(fi) + 0.5) / float(FPS), 3),
            bbox_norm=[round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
            area_fraction=round(float((pm >= prob_thresh).sum()) / max(1.0, float(valid_sp.sum())), 4),
            peak_prob=round(max_p, 4),
        ))
    return regions
