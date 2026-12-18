"""HoST v6.6 visual-only architecture (FF++ c23 fair-comparison flagship, Mean FAR <= 5% target):
- AdaptedDINOv3V66: Frozen DINOv3-ViT-L/16 with GenD-style all-24-block LayerNorm tuning (~100K params,
  zero unconstrained attention/MLP LoRA) + gradient checkpointing + [CLS] & 4-depth patch extraction
- HypersphericalGlobalHead: Norm-bounded unit-sphere cosine classifier on [CLS] + face/mouth ROI tokens
  averaged across window frames (delivers GenD-level face-swap accuracy and cross-domain FAR stability)
- CosineSTHostSHDC: Unit-sphere spatial & temporal host-differential conditioning (bounded cosine
  residuals d_sp = u - u_sp, d_tm = u - u_tm; zero 1/sigma_bg blowup, zero output LayerNorm, zero dead q/h_abs)
- SpatialPatchAggregatorV3: 2D+1D PE patch aggregator with mask-free bounded cosine pooling
  (breaks v6.5's forward-pass mask_logits false-alarm feedback loop)
- CosineFastForensics: 20 Hz native-resolution SRM + constrained Bayar stream with L2-normalized
  feature differences (eliminates v6.5's 69.5% mouth.stem LayerNorm gradient explosion)
- DualScoreTimelineV66: Soft RMS-floor scaling, proper inverted dropout, and smooth calibrated log-odds
  OR fusion of global hyperspherical + spatio-temporal local scores
- Unilateral Anti-FAR objective: one-sided upper-tail SmoothL1 clamp (preserves deep genuine negative
  margins), LN anchor regularization, and balanced MIL.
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
    masks,
    mean_valid,
)
from host_forensics.models.v65 import ConstrainedBayarConv2d, _SEBlock, _event_loss, _smoothed_bce, _topk_valid_mean


def _soft_rms_scale(x, dim=1, floor=1.0):
    """RMS scaling with a non-zero floor so near-zero genuine residuals stay near zero
    (unlike LayerNorm, which amplifies tiny genuine noise to unit variance and explodes 1/std gradients)."""
    rms = x.float().square().mean(dim=dim, keepdim=True).add(floor * floor).sqrt()
    return (x.float() / rms).to(x.dtype)


class AdaptedDINOv3V66(nn.Module):
    """DINOv3-ViT-L/16 with all-24-block LayerNorm tuning (GenD-style, ~100K params) & gradient checkpointing.

    All attention & MLP projection matrices remain 100% frozen, preserving cross-domain semantic
    invariance while letting all 4 tap depths (6, 12, 18, 24) and the [CLS] token adapt smoothly.
    """

    def __init__(self, vision_chunk=32, tune_ln=True, grad_checkpointing=True, vision_model=None):
        super().__init__()
        self.vision = vision_model if vision_model is not None else encoder(VISION_ENCODER)
        self.vision.requires_grad_(False).eval()
        self.vision_chunk = int(vision_chunk)
        self.tune_ln = bool(tune_ln)
        self.grad_checkpointing = bool(grad_checkpointing)
        self._ln_param_names: list[str] = []

        if self.tune_ln:
            for mod_name, mod in self.vision.named_modules():
                if isinstance(mod, nn.LayerNorm):
                    for pname, p in mod.named_parameters(recurse=False):
                        p.requires_grad_(True)
                        full = f"{mod_name}.{pname}" if mod_name else pname
                        self._ln_param_names.append(full)
                        buf_name = "ln0_" + full.replace(".", "_")
                        self.register_buffer(buf_name, p.detach().clone().float(), persistent=False)

        if self.grad_checkpointing and self.tune_ln and hasattr(self.vision, "gradient_checkpointing_enable"):
            try:
                self.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.vision.gradient_checkpointing_enable()

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def ln_anchor_loss(self):
        """Mild L2 anchor keeping tuned LayerNorm weights close to pretrained DINOv3."""
        if not self._ln_param_names:
            return self.mean.new_zeros(())
        params = dict(self.vision.named_parameters())
        terms = []
        for full in self._ln_param_names:
            p = params[full]
            p0 = getattr(self, "ln0_" + full.replace(".", "_"))
            terms.append((p.float() - p0).square().mean())
        return torch.stack(terms).mean()

    def forward(self, frames, depth_weights):
        grad_ctx = torch.enable_grad() if (self.tune_ln and self.training) else torch.no_grad()
        with grad_ctx:
            b, t, _, h_in, w_in = frames.shape
            n_patches = (h_in // 16) * (w_in // 16)
            x = (frames.flatten(0, 1) - self.mean) / self.std
            w_d = depth_weights.softmax(0)
            patch_chunks, cls_chunks = [], []
            for chunk in x.split(self.vision_chunk):
                out = self.vision(chunk, output_hidden_states=True)
                cls_chunks.append(out.last_hidden_state[:, 0])
                fused = None
                for i, idx in enumerate(TAP_LAYERS):
                    h = out.last_hidden_state[:, -n_patches:] if idx == 24 else F.layer_norm(
                        out.hidden_states[idx][:, -n_patches:], (1024,)
                    )
                    term = h * w_d[i]
                    fused = term if fused is None else (fused + term)
                patch_chunks.append(fused)
                del out
            patches = torch.cat(patch_chunks, dim=0).view(b, t, n_patches, 1024)
            cls_tok = torch.cat(cls_chunks, dim=0).view(b, t, 1024)
            return patches, cls_tok


class HypersphericalGlobalHead(nn.Module):
    """Norm-bounded unit-sphere global forgery detector (GenD-style LinearNorm + residual sphere adapter).

    Averages frame-level cosine log-odds over valid frames in the 4 s window, providing strong
    full-clip face-swap/reenactment accuracy and bounded OOD behavior without single-frame spikes.
    """

    def __init__(self, dim=1024, hidden=256):
        super().__init__()
        self.res_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)
        self.proto = nn.Parameter(torch.randn(2, dim) * 0.05)
        self.scale_logit = nn.Parameter(torch.tensor(0.0))  # 4 + 12 * sigmoid(0) = 10.0
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, cls_tokens, patch_tokens, regions, context_mask):
        u_cls = F.normalize(cls_tokens.float(), dim=-1, eps=1e-5)
        face_tok = (regions[:, :, 0:1].float() @ patch_tokens.float()).squeeze(2)
        mouth_tok = (regions[:, :, 1:2].float() @ patch_tokens.float()).squeeze(2)
        u_face = F.normalize(face_tok, dim=-1, eps=1e-5)
        u_mouth = F.normalize(mouth_tok, dim=-1, eps=1e-5)
        u_in = F.normalize(u_cls + 0.50 * u_face + 0.25 * u_mouth, dim=-1, eps=1e-5)

        s_dim = math.sqrt(float(u_in.shape[-1]))
        delta = self.res_mlp((u_in * s_dim).to(cls_tokens.dtype)).float() / s_dim
        u_emb = F.normalize(u_in + 0.25 * delta, dim=-1, eps=1e-5)

        w_proto = F.normalize(self.proto.float(), dim=-1, eps=1e-5)
        scale = 4.0 + 12.0 * torch.sigmoid(self.scale_logit.float())
        cos_real = torch.einsum("btd,d->bt", u_emb, w_proto[0])
        cos_fake = torch.einsum("btd,d->bt", u_emb, w_proto[1])
        frame_logits = scale * (cos_fake - cos_real) + self.bias.float()

        cm = context_mask.float()
        has_valid = context_mask.any(dim=1)
        mean_logit = (frame_logits * cm).sum(dim=1) / cm.sum(dim=1).clamp_min(1.0)
        global_score = torch.where(
            has_valid,
            8.0 * torch.tanh(mean_logit / 8.0),
            torch.full_like(mean_logit, -1e4),
        )
        return dict(
            global_score=global_score,
            frame_logits=frame_logits,
            u_emb=u_emb,
            cos_real=cos_real,
            cos_fake=cos_fake,
        )


class CosineSTHostSHDC(nn.Module):
    """Unit-Sphere Spatio-Temporal Host-Differential Conditioning.

    Replaces v6.5's unstable (z - mu_bg) / sigma_bg standardization (which blew up on plain studio
    walls/bokeh) and trailing LayerNorms (which fought host_align and amplified genuine noise) with:
      1. Unit-sphere normalization u = normalize(z) per patch token
      2. Bounded spatial host residual  d_sp = u - u_sp  (||d_sp||_2 in [0, 2]), bias-free projection
      3. Bounded temporal host residual d_tm = u - u_tm  (||d_tm||_2 in [0, 2]), bias-free projection
      4. Always-active bounded semantic stream h_sem(u) with proper inverted dropout (eliminates
         v6.5's untrained h_abs fallback and dead collapsed q gate).
    """

    def __init__(self, width=256, sem_drop_prob=0.15):
        super().__init__()
        self.sem_drop_prob = float(sem_drop_prob)
        self.anchor_gate = nn.Sequential(
            nn.Linear(1024, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # Bias-free residual projections so d_sp == 0 / d_tm == 0 maps strictly to 0!
        self.sp_diff_proj = nn.Sequential(
            nn.Linear(1024, width, bias=False),
            nn.GELU(),
            nn.Linear(width, width, bias=False),
        )
        self.tm_diff_proj = nn.Sequential(
            nn.Linear(1024, width, bias=False),
            nn.GELU(),
            nn.Linear(width, width, bias=False),
        )
        self.sem_proj = nn.Sequential(
            nn.Linear(1024, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.sp_gain = nn.Parameter(torch.ones(width))
        self.tm_gain = nn.Parameter(torch.ones(width))
        self.sem_gain_logit = nn.Parameter(torch.zeros(width))  # 0.60 * sigmoid(0) = 0.30

    def forward(self, tokens, ref, face_mask, context_mask):
        b, t, p, d = tokens.shape
        s_rms = math.sqrt(float(d))
        u = F.normalize(tokens.float(), dim=-1, eps=1e-5)  # (B, T, P, 1024)

        # Median-centered unit-RMS anchor gate (strictly bounded, O(1) variance, zero 1/std blowup)
        u_med = u.median(dim=2, keepdim=True).values
        alpha_logits = self.anchor_gate(((u - u_med) * s_rms).to(tokens.dtype)).squeeze(-1).float()
        alpha = torch.sigmoid(alpha_logits)

        # 1. Spatial host prototype strictly on outside-face patches `ref`
        support = ref.sum(dim=-1)
        min_sup = max(12, int(round(0.045 * p)))
        has_sup = support >= min_sup
        has_sup_f = has_sup[:, :, None, None].float()

        w_sp = (alpha.pow(2.0) + 0.05) * ref.float()
        w_sp = w_sp / w_sp.sum(dim=-1, keepdim=True).clamp_min(1e-5)
        u_sp = F.normalize(torch.einsum("btp,btpd->btd", w_sp, u), dim=-1, eps=1e-5).unsqueeze(2)
        d_sp = (u - u_sp) * has_sup_f
        cos_sp = (1.0 - (u * u_sp).sum(dim=-1)).clamp(0.0, 2.0) * has_sup[:, :, None].float()

        # 2. Temporal host prototype per patch location across valid frames (t=1..T)
        face_w = face_mask.float() / face_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        frame_alpha = torch.where(
            face_mask.any(dim=-1),
            (alpha * face_w).sum(dim=-1),
            alpha.mean(dim=-1),
        )
        w_tm = (frame_alpha.pow(2.0) + 0.05) * context_mask.float()
        w_tm = w_tm / w_tm.sum(dim=1, keepdim=True).clamp_min(1e-5)
        u_tm = F.normalize(torch.einsum("bt,btpd->bpd", w_tm, u), dim=-1, eps=1e-5).unsqueeze(1)
        has_tm = context_mask.sum(dim=1) >= 3
        has_tm_f = has_tm[:, None, None].float()
        d_tm = (u - u_tm) * has_tm_f.unsqueeze(-1)
        cos_tm = (1.0 - (u * u_tm).sum(dim=-1)).clamp(0.0, 2.0) * has_tm_f

        h_sp = self.sp_diff_proj((d_sp * s_rms).to(tokens.dtype)) * self.sp_gain.to(tokens.dtype) * has_sup_f.to(tokens.dtype)
        h_tm = self.tm_diff_proj((d_tm * s_rms).to(tokens.dtype)) * self.tm_gain.to(tokens.dtype) * has_tm_f.unsqueeze(-1).to(tokens.dtype)

        sem_gain = (0.60 * torch.sigmoid(self.sem_gain_logit)).to(tokens.dtype)
        h_sem = self.sem_proj((u * s_rms).to(tokens.dtype)) * sem_gain
        if self.training and self.sem_drop_prob > 0.0:
            keep = (torch.rand((b, 1, 1, 1), device=tokens.device) >= self.sem_drop_prob).to(tokens.dtype)
            h_sem = h_sem * (keep / (1.0 - self.sem_drop_prob))

        out = h_sem + h_sp + h_tm
        return dict(
            tokens=out,
            alpha=alpha,
            alpha_logits=alpha_logits,
            cos_sp=cos_sp,
            cos_tm=cos_tm,
            h_sp_diff=h_sp,
            h_tm_diff=h_tm,
            h_sem=h_sem,
            has_sup=has_sup,
        )


class SpatialPatchAggregatorV3(nn.Module):
    """Spatio-temporal patch aggregator with mask-free bounded cosine pooling (no FA feedback loop)."""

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

    def forward(self, patch_tokens, regions, cos_sp, cos_tm, alpha, context_mask):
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

        # Auxiliary spatial mask output (completely decoupled from pooling attention!)
        mask_logits = self.mask_head(sp_out).squeeze(-1)

        # Smooth, bounded cosine-anomaly pooling (zero mask_logits feedback loop!)
        fg_bias = ((regions[:, :, 0] > 0) | (regions[:, :, 1] > 0)).float()
        pool_score = 2.0 * (cos_sp + cos_tm) + 0.5 * fg_bias
        attn_w = torch.softmax(pool_score, dim=-1).to(sp_out.dtype)
        anom_pool = torch.einsum("btp,btpw->btw", attn_w, sp_out)

        reg = regions.to(sp_out.dtype) @ sp_out  # (B, T, 4, W)
        fg_pool = 0.5 * (reg[:, :, 0] + reg[:, :, 1])

        k_top = max(1, int(round(0.10 * p)))
        top_cos_sp = torch.topk(cos_sp, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
        top_cos_tm = torch.topk(cos_tm, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
        face_sp = (regions[:, :, 0] * cos_sp).sum(-1, keepdim=True)
        mouth_sp = (regions[:, :, 1] * cos_sp).sum(-1, keepdim=True)
        ring_sp = (regions[:, :, 2] * cos_sp).sum(-1, keepdim=True)
        mouth_tm = (regions[:, :, 1] * cos_tm).sum(-1, keepdim=True)
        ring_tm = (regions[:, :, 2] * cos_tm).sum(-1, keepdim=True)
        forged_a = ((1.0 - alpha) * regions[:, :, 0]).sum(-1, keepdim=True)
        scalars = torch.cat([
            top_cos_sp,
            top_cos_tm,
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


class CosineFastForensics(nn.Module):
    """20 Hz native-resolution SRM + Constrained Bayar stream with bounded unit-sphere differences.

    Fixes v6.5's critical gradient explosion (69.5% of total grad norm in mouth.stem) by replacing
    LayerNorm(f_m - fm_med) with L2-normalized embedding differences (u_m - u_m_med in [-2, 2]).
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
        # 3 unit-sphere diffs (3 * out_dim) + 3 explicit cosine-distance scalars
        self.fuse = nn.Conv1d(out_dim * 3 + 3, out_dim, 1, bias=False)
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

        u_m = F.normalize(f_m.float(), dim=-1, eps=1e-4)
        u_u = F.normalize(f_u.float(), dim=-1, eps=1e-4)
        u_h = F.normalize(f_h.float(), dim=-1, eps=1e-4)

        with torch.no_grad():
            um_masked = u_m.detach().masked_fill(~visible[..., None], float("nan"))
            um_med = um_masked.nanmedian(dim=1, keepdim=True).values.nan_to_num(0.0)
            um_med = F.normalize(um_med, dim=-1, eps=1e-4)
        has_tm = (visible.sum(dim=1) >= 6)[:, None, None].float()

        s_fast = math.sqrt(float(self.out_dim))
        c_lip = (u_m - u_u) * s_fast
        c_temp = (u_m - um_med) * s_fast * has_tm
        c_swap = (u_u - u_h) * s_fast
        cos_lip = (1.0 - (u_m * u_u).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)
        cos_temp = (1.0 - (u_m * um_med).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0) * has_tm
        cos_swap = (1.0 - (u_u * u_h).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)

        feats = torch.cat([c_lip, c_temp, c_swap, cos_lip, cos_temp, cos_swap], dim=-1).to(f_m.dtype)
        z = self.fuse(feats.transpose(1, 2))
        vis_f = visible[:, None].to(z.dtype)
        for layer in self.temporal:
            z = z + layer(z * vis_f)
        if z.shape[-1] != 80:
            z = F.interpolate(z * vis_f, size=80, mode="linear", align_corners=False)
            aux_valid = F.interpolate((visible & valid)[:, None].float(), size=80, mode="nearest")[:, 0].bool()
            vis_out = F.interpolate(visible[:, None].float(), size=80, mode="nearest")[:, 0].bool()
        else:
            z = z * vis_f
            aux_valid = visible & valid
            vis_out = visible

        aux_logits = self.aux_head(z).squeeze(1).float().masked_fill(~aux_valid, -1e4)
        aux_has_valid = aux_valid.any(dim=1)
        aux_raw = _topk_valid_mean(aux_logits, aux_valid, k=8)
        aux_score = torch.where(aux_has_valid, 8.0 * torch.tanh(aux_raw / 8.0), torch.full_like(aux_raw, -1e4))
        return z, aux_score, aux_logits, aux_valid, aux_has_valid, vis_out


class DualScoreTimelineV66(nn.Module):
    """20 Hz temporal localization head + smooth calibrated OR fusion of global & local scores.

    Fixes v6.5's timeline bugs:
      - Soft RMS-floor scaling (floor=1.0) preserves near-zero genuine residuals (no LayerNorm blowup)
      - Re-masks fast_n by `visible` so invisible frames inject exact 0.0 (never LayerNorm.bias)
      - Proper 1/(1-p) inverted dropout on DINO branch
      - Smooth k=8 (0.40 s) local readout fused with HypersphericalGlobalHead via log-odds OR (tau=1.5)
    """

    def __init__(self, low_dim, fast_dim, width, dino_drop_prob=0.15, fuse_tau=1.5):
        super().__init__()
        self.dino_drop_prob = float(dino_drop_prob)
        self.fuse_tau = float(fuse_tau)
        self.low_scale = nn.Parameter(torch.ones(1, low_dim, 1))
        self.fast_scale = nn.Parameter(torch.ones(1, fast_dim, 1))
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

    def forward(self, low, fast, valid, fast_visible, global_score, has_fast=True):
        vf = valid[:, None].to(low.dtype)
        low_n = _soft_rms_scale(low, dim=1, floor=1.0) * self.low_scale.to(low.dtype) * vf
        if not has_fast:
            fast_n = torch.zeros_like(fast)
        else:
            f_mask = (valid & fast_visible)[:, None].to(fast.dtype)
            fast_n = _soft_rms_scale(fast, dim=1, floor=1.0) * self.fast_scale.to(fast.dtype) * f_mask
            if self.training and self.dino_drop_prob > 0.0:
                b = low_n.shape[0]
                keep = (torch.rand((b, 1, 1), device=low_n.device) >= self.dino_drop_prob).to(low_n.dtype)
                low_n = low_n * (keep / (1.0 - self.dino_drop_prob))

        h = self.project(torch.cat([low_n, fast_n], dim=1))
        for block in self.blocks:
            h = h + block(h * vf)

        y = self.loc_head(h).float()
        has_valid = valid.any(1)
        logits = y[:, 0].masked_fill(~valid, -1e4)
        local_raw = _topk_valid_mean(logits, valid, k=8)
        local_score = torch.where(has_valid, 8.0 * torch.tanh(local_raw / 8.0), torch.full_like(local_raw, -1e4))

        # Smooth calibrated log-odds OR fusion:
        # - Both genuine (-3, -3) -> -3.0
        # - Mild blip in 1 branch (+0.5, -3.0) -> -0.39 (suppressed!)
        # - Strong full-clip swap (+4.0, -1.0) OR strong 0.3s lip-sync (-1.0, +4.0) -> +3.01!
        tau = self.fuse_tau
        valid_g = global_score > -1e3
        fused_raw = tau * (torch.logaddexp(global_score / tau, local_score / tau) - math.log(2.0))
        fused_raw = torch.where(valid_g, fused_raw, local_score)
        capped_score = 8.0 * torch.tanh(fused_raw / 8.0)
        score = torch.where(has_valid, capped_score, torch.full_like(capped_score, -1e4))
        return score, logits, F.softplus(y[:, 1:].transpose(1, 2)), has_valid, local_score


class HoSTV66(nn.Module):
    """Visual-only HoST v6.6 Detector & Spatio-Temporal Localizer (FF++ c23 flagship)."""

    def __init__(
        self,
        width=256,
        fast=True,
        ctx_size=320,
        vision_chunk=32,
        tune_ln=True,
        grad_checkpointing=True,
        dino_drop_prob=0.15,
        sem_drop_prob=0.15,
        fuse_tau=1.5,
        vision_model=None,
    ):
        super().__init__()
        self.visual_only = True
        self.width = width
        self.fast = fast
        self.ctx_size = ctx_size
        self.patch_grid = ctx_size // 16
        self.n_patches = self.patch_grid * self.patch_grid
        self.tune_ln = bool(tune_ln)

        self.frozen = AdaptedDINOv3V66(
            vision_chunk=vision_chunk,
            tune_ln=tune_ln,
            grad_checkpointing=grad_checkpointing,
            vision_model=vision_model,
        )
        self.depth = nn.Parameter(torch.zeros(len(TAP_LAYERS)))
        self.global_head = HypersphericalGlobalHead(dim=1024, hidden=width)
        self.ref = CosineSTHostSHDC(width=width, sem_drop_prob=sem_drop_prob)
        self.aggregator = SpatialPatchAggregatorV3(width=width, n_patches=self.n_patches, n_frames=16)
        self.mouth = CosineFastForensics(out_dim=160)
        self.video = DualScoreTimelineV66(
            low_dim=width, fast_dim=160, width=width, dino_drop_prob=dino_drop_prob, fuse_tau=fuse_tau,
        )

        axis = torch.arange(self.patch_grid) * 16 + 8
        self.register_buffer("grid", torch.cartesian_prod(axis, axis).flip(-1).float())

    def train(self, mode=True):
        super().train(mode)
        # DINOv3 has zero dropout (attention_dropout=0, drop_path_rate=0) and no BatchNorm;
        # keeping vision.train(mode) when grad_checkpointing is active lets HF transformers
        # actually invoke gradient checkpointing across all 24 layers while any dropout stays eval.
        if mode and self.tune_ln and self.frozen.grad_checkpointing:
            self.frozen.vision.train(True)
            for m in self.frozen.vision.modules():
                if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                    m.eval()
        else:
            self.frozen.vision.eval()
        self.frozen.training = mode
        return self

    def _is_backbone_trainable_key(self, k: str) -> bool:
        if not k.startswith("frozen."):
            return True
        if not self.tune_ln:
            return False
        # Matches both transformers 4.x (`frozen.vision.layer.X.norm1.weight`)
        # and 5.x (`frozen.vision.model.layer.X.norm1.weight`) plus final `frozen.vision.norm.*`
        tail = k.split(".")[-2] if k.count(".") >= 2 else ""
        return tail in ("norm", "norm1", "norm2", "layernorm", "layernorm_before", "layernorm_after")

    def trainable_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if self._is_backbone_trainable_key(k)}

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
        bad_missing = [k for k in missing if self._is_backbone_trainable_key(k)]
        if extra or bad_missing:
            raise ValueError(f"Incompatible v6.6 checkpoint: extra={extra[:5]}, missing={bad_missing[:5]}")

    def forward(self, batch):
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255.0
        b, t = rgb.shape[:2]
        z_patches, z_cls = self.frozen(rgb, depth_weights=self.depth)

        idx = torch.linspace(0, batch["valid"].shape[1] - 1, t, device=z_patches.device).round().long()
        context_mask = batch["valid"][:, idx]
        vis_ctx = batch["visible"][:, idx]
        regions, ref = masks(batch["track"], self.grid, vis_ctx)
        face_mask = (regions[:, :, 0] > 0) & vis_ctx.unsqueeze(-1)

        glob = self.global_head(z_cls, z_patches, regions, context_mask)
        shdc = self.ref(z_patches, ref, face_mask, context_mask)
        frame_feat, mask_logits = self.aggregator(
            shdc["tokens"], regions, shdc["cos_sp"], shdc["cos_tm"], shdc["alpha"], context_mask,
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
            fast, fast_score, fast_logits, fast_valid, fast_has_valid, fast_vis = self.mouth(
                batch["mouth"], batch["upper_face"], batch["host_ring"], batch["visible"], vm,
            )
        else:
            fast = low.new_zeros((b, 160, 80))
            fast_score = low.new_full((b,), -1e4)
            fast_logits = low.new_full((b, 80), -1e4)
            fast_valid = torch.zeros_like(vm)
            fast_has_valid = torch.zeros((b,), dtype=torch.bool, device=low.device)
            fast_vis = torch.zeros_like(vm)

        v_score, v_logits, v_bounds, v_has_valid, local_score = self.video(
            low, fast, vm, fast_vis, glob["global_score"], has_fast=self.fast,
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
            global_score=glob["global_score"],
            local_score=local_score,
            cos_real=glob["cos_real"],
            cos_fake=glob["cos_fake"],
            fast_score=fast_score,
            fast_logits=fast_logits,
            fast_valid=fast_valid,
            fast_has_valid=fast_has_valid,
            mask_logits=mask_logits,
            alpha=shdc["alpha"],
            alpha_logits=shdc["alpha_logits"],
            h_sp_diff=shdc["h_sp_diff"],
            h_tm_diff=shdc["h_tm_diff"],
            ref_mask=ref,
            face_mask=face_mask,
            context_mask=context_mask,
        )


def _unilateral_tail_loss(sc, clean_mask, margin=-1.0):
    """One-sided upper-tail SmoothL1 clamp on genuine scores.

    Unlike v6.5's bilateral var_term (which pulled confident -3.5 genuines UP to -1.3),
    confident genuine scores below `margin` incur ZERO loss, while upward genuine drift
    above `margin` is pulled down smoothly without quadratic gradient explosions.
    """
    if not clean_mask.any():
        return sc.new_zeros(())
    excess = F.relu(sc[clean_mask].float() - float(margin))
    return F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=1.0)


def objective_v66(
    out,
    batch,
    model,
    rank_weight=0.25,
    tail_weight=0.40,
    mask_weight=0.20,
    anchor_weight=0.30,
    align_weight=0.15,
    aux_fast_weight=0.25,
    ln_reg_weight=0.05,
):
    scores = out["score"][:, 0]
    local_scores = out["local_score"]
    global_scores = out["global_score"]
    labels = batch["labels"][:, 0]
    has_valid = out["has_valid"][:, 0]
    y = labels.clamp_min(0)
    vis_known = (labels >= 0) & has_valid
    clean_v = (labels == 0) & has_valid

    # Full-clip mask for the frame-averaged hyperspherical global head (excludes short localized edits!)
    is_full_fake = batch.get("is_full_fake")
    if is_full_fake is None:
        global_known = vis_known
    else:
        global_known = (clean_v | ((labels == 1) & (is_full_fake > 0.5))) & has_valid & (global_scores > -1e3)

    # 1. Unified + local + hyperspherical global detection loss
    det_main = mean_valid(_smoothed_bce(scores, y, eps=0.01), vis_known)
    det_local = mean_valid(_smoothed_bce(local_scores, y, eps=0.01), vis_known)
    det_global = mean_valid(_smoothed_bce(global_scores, y, eps=0.01), global_known)

    # Mild hyperspherical cosine margin on global head (pushes real->proto[0], full-fake->proto[1])
    cm_w = out["context_mask"].float()
    c_real_m = (out["cos_real"] * cm_w).sum(dim=1) / cm_w.sum(dim=1).clamp_min(1.0)
    c_fake_m = (out["cos_fake"] * cm_w).sum(dim=1) / cm_w.sum(dim=1).clamp_min(1.0)
    sphere_margin = torch.where(
        y > 0.5,
        F.relu(0.30 - (c_fake_m - c_real_m)),
        F.relu(0.30 - (c_real_m - c_fake_m)),
    )
    det_sphere = mean_valid(sphere_margin, global_known)
    det_loss = 0.45 * det_main + 0.25 * det_local + 0.30 * det_global + 0.20 * det_sphere

    # 2. Auxiliary 20 Hz fast-stream supervision (bounded cosine differences -> clean gradients!)
    fast_known = (labels >= 0) & out["fast_has_valid"]
    aux_det = mean_valid(_smoothed_bce(out["fast_score"], y, eps=0.01), fast_known)
    aux_evt = _event_loss(out["fast_logits"], batch["event"][:, 0], out["fast_valid"])
    aux_fast = aux_det + 0.50 * aux_evt

    # 3. Paired margin ranking (edited view must outscore matched original view)
    changed = (labels[0::2] == 0) & (labels[1::2] == 1) & has_valid[0::2] & has_valid[1::2]
    rank = mean_valid(F.relu(1.5 - (scores[1::2] - scores[0::2])), changed)

    # 4. All-corpora genuine event=0 + localized temporal splice/SBV event & per-event DIoU
    ev_gt = batch["event"][:, 0]
    event = _event_loss(out["logits"][:, 0], ev_gt, out["valid"][:, 0])

    bx, bt = out["bounds"][:, 0], batch["bounds"][:, 0]
    has_loc = batch.get("has_local_bounds")
    loc_clip = torch.ones_like(labels, dtype=torch.bool) if has_loc is None else (has_loc > 0.5)
    pos_bins = (ev_gt > 0.5) & out["valid"][:, 0] & loc_clip[:, None]
    overlap = torch.minimum(bx, bt).sum(-1)
    union = torch.maximum(bx, bt).sum(-1).clamp_min(1e-5)
    centers = (bx[..., 1] - bx[..., 0] - bt[..., 1] + bt[..., 0]) / 2.0
    diou_bin = 1.0 - overlap / union + (centers / union).square()
    clip_pos_counts = pos_bins.sum(dim=1)
    has_pos_clip = clip_pos_counts > 0
    if has_pos_clip.any():
        clip_diou = (diou_bin * pos_bins.float()).sum(dim=1) / clip_pos_counts.clamp_min(1).float()
        diou = clip_diou[has_pos_clip].mean()
    else:
        diou = scores.new_zeros(())

    # 5. Spatial mask supervision (exact on genuine/spliced/SBV + weak MIL on full-clip FF++ fakes)
    pm_gt = batch["patch_mask"]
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

    unmasked_fake = (labels == 1) & (~pm_known.any(dim=(1, 2, 3))) & has_valid
    ctx_m = out["context_mask"]
    if unmasked_fake.any():
        ml_flat = pm_logits.flatten(2)
        ref_m = out["ref_mask"] & ctx_m.unsqueeze(-1)
        face_m = out["face_mask"] & ctx_m.unsqueeze(-1)
        bg_sel = ref_m & unmasked_fake[:, None, None]
        bg_zero = mean_valid(F.binary_cross_entropy_with_logits(ml_flat, torch.zeros_like(ml_flat), reduction="none"), bg_sel)
        mp_flat = torch.sigmoid(ml_flat)
        mil_terms = []
        for bi in torch.nonzero(unmasked_fake, as_tuple=False).flatten():
            fm, rm = face_m[bi], ref_m[bi]
            if fm.sum() >= 8 and rm.sum() >= 8:
                f_vals = mp_flat[bi][fm]
                k_f = max(1, int(round(0.15 * f_vals.numel())))
                top_f = torch.topk(f_vals, k=k_f).values.mean()
                mean_r = mp_flat[bi][rm].mean()
                mil_terms.append(F.relu(0.35 - (top_f - mean_r)))
        mil_sep = torch.stack(mil_terms).mean() if mil_terms else scores.new_zeros(())
        mask_loss = mask_loss + 0.25 * (bg_zero + mil_sep)

    # 6. Balanced authenticity anchor loss (fixes v6.5 per-sample list weighting imbalance)
    anc_logits = out["alpha_logits"].float()
    anc_probs = out["alpha"].float()
    pm_flat = pm_gt.flatten(2)
    exact_anc = (pm_flat >= 0) & ctx_m.unsqueeze(-1)
    anc_exact_loss = scores.new_zeros(())
    if exact_anc.any():
        gt_pristine = 1.0 - pm_flat.clamp(0.0, 1.0)
        anc_exact_loss = mean_valid(
            F.binary_cross_entropy_with_logits(anc_logits, gt_pristine, reduction="none"),
            exact_anc,
        )
    anc_weak_loss = scores.new_zeros(())
    if unmasked_fake.any():
        ref_uf = out["ref_mask"] & ctx_m.unsqueeze(-1) & unmasked_fake[:, None, None]
        ref_bce = mean_valid(
            F.binary_cross_entropy_with_logits(anc_logits, torch.ones_like(anc_logits), reduction="none"),
            ref_uf,
        ) if ref_uf.any() else scores.new_zeros(())
        hinge_terms = []
        for bi in torch.nonzero(unmasked_fake, as_tuple=False).flatten():
            fm = out["face_mask"][bi] & ctx_m[bi].unsqueeze(-1)
            rm = out["ref_mask"][bi] & ctx_m[bi].unsqueeze(-1)
            if fm.sum() >= 8 and rm.sum() >= 8:
                r_mean = anc_probs[bi][rm].mean()
                f_vals = anc_probs[bi][fm]
                k_b = max(1, int(round(0.15 * f_vals.numel())))
                f_bot = torch.topk(f_vals, k=k_b, largest=False).values.mean()
                hinge_terms.append(F.relu(0.80 - r_mean) + F.relu(0.45 - (r_mean - f_bot)))
        anc_hinge = torch.stack(hinge_terms).mean() if hinge_terms else scores.new_zeros(())
        anc_weak_loss = 0.5 * (ref_bce + anc_hinge)
    anchor_loss = anc_exact_loss + 0.5 * anc_weak_loss

    # 7. Genuine spatial & temporal host-residual alignment (effective without output LayerNorm!)
    if clean_v.any():
        cm_clean = (ctx_m & clean_v[:, None]).unsqueeze(-1).unsqueeze(-1).float()
        denom_c = cm_clean.sum().clamp_min(1.0) * out["h_sp_diff"].shape[2] * out["h_sp_diff"].shape[3]
        align_sp = (out["h_sp_diff"].float().square() * cm_clean).sum() / denom_c
        align_tm = (out["h_tm_diff"].float().square() * cm_clean).sum() / denom_c
        host_align = align_sp + align_tm
    else:
        host_align = scores.new_zeros(())

    # 8. Unilateral upper-tail anti-FAR clamp across all three score readouts
    tail_loss = (
        0.45 * _unilateral_tail_loss(scores, clean_v, margin=-1.0)
        + 0.30 * _unilateral_tail_loss(global_scores, clean_v & (global_scores > -1e3), margin=-1.0)
        + 0.25 * _unilateral_tail_loss(local_scores, clean_v, margin=-1.0)
    )

    # 9. LayerNorm anchor regularization (preserves pretrained DINOv3 cross-domain invariance)
    ln_reg = model.frozen.ln_anchor_loss()

    loss = (
        det_loss
        + aux_fast_weight * aux_fast
        + 0.65 * event
        + 0.60 * diou
        + rank_weight * rank
        + mask_weight * mask_loss
        + anchor_weight * anchor_loss
        + align_weight * host_align
        + tail_weight * tail_loss
        + ln_reg_weight * ln_reg
    )

    parts = torch.stack([
        det_loss, aux_fast, event, diou, rank, mask_loss, anchor_loss, host_align, tail_loss, ln_reg,
    ]).detach()
    return loss, parts
