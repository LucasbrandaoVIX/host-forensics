"""Motion-Noise Forensic Residual Stem (MN-Stem).

Captures low-level camera ISP/VAE quantization discontinuities (via zero-DC Bayar + SRM filters)
and optical-flow inpainting/stitching residuals (via local correlation cost-volume warping error),
directly addressing the 0.135 mIoU Object-Removal blind spot of purely semantic ViT/MLLM detectors.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from host_forensics.config import MNStemConfig


class BayarConv2d(nn.Module):
    """Constrained 5x5 zero-DC forensic convolution (Bayar & Stamm, IEEE TIFS).

    Enforces dynamically on every forward pass:
        K[:, :, center, center] = -1.0
        sum_{(u,v) != center} K[:, :, u, v] = +1.0
    so scene luminance/color content is suppressed and local resampling/VAE noise passes through.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 12, kernel_size: int = 5) -> None:
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 3:
            raise ValueError("BayarConv2d requires an odd kernel_size >= 3.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        # Parameterize unconstrained off-center weights
        num_off_center = kernel_size * kernel_size - 1
        self.raw_off_weights = nn.Parameter(
            torch.randn(out_channels, in_channels, num_off_center) * 0.1
        )

    def constrained_weight(self) -> torch.Tensor:
        # Normalize off-center weights per (out_channel, in_channel) via softmax so sum == 1/in_channels
        # ensuring sum over spatial != center across RGB sums cleanly to +1 against center -1/in_channels,
        # or per-channel zero-DC: sum_{(u,v)!=c} K[o, i, u, v] = +1 and K[o, i, c, c] = -1.
        off_norm = F.softmax(self.raw_off_weights, dim=-1)  # sums to +1.0 over off-center positions
        k2 = self.kernel_size * self.kernel_size
        center_idx = k2 // 2

        weight_flat = torch.empty(
            self.out_channels,
            self.in_channels,
            k2,
            device=self.raw_off_weights.device,
            dtype=self.raw_off_weights.dtype,
        )
        weight_flat[:, :, :center_idx] = off_norm[:, :, :center_idx]
        weight_flat[:, :, center_idx] = -1.0
        weight_flat[:, :, center_idx + 1 :] = off_norm[:, :, center_idx:]
        return weight_flat.view(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.constrained_weight()
        return F.conv2d(x, w.to(dtype=x.dtype), padding=self.padding)


class SRMFilterBank(nn.Module):
    """Fixed Spatial Rich Model (SRM) high-pass residual filters applied per RGB channel (9 output channels)."""

    def __init__(self) -> None:
        super().__init__()
        q1 = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, -1, 2, -1, 0],
                [0, 2, -4, 2, 0],
                [0, -1, 2, -1, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=torch.float32,
        ) / 4.0
        q2 = torch.tensor(
            [
                [-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1],
            ],
            dtype=torch.float32,
        ) / 12.0
        q3 = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, -2, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=torch.float32,
        ) / 2.0

        base = torch.stack([q1, q2, q3], dim=0).unsqueeze(1)  # (3, 1, 5, 5)
        # Depthwise across 3 RGB channels -> (9, 1, 5, 5) with groups=3
        kernels = base.repeat(3, 1, 1, 1)
        self.register_buffer("kernels", kernels, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(
            F.conv2d(x, self.kernels.to(dtype=x.dtype), padding=2, groups=3),
            min=-3.0,
            max=3.0,
        )


class LocalCostVolumeMotionResidual(nn.Module):
    """Computes local neighborhood correlation cost-volume entropy and forward-backward motion residual.

    Unlike heavy external optical flow networks, this operates at 1/4 spatial resolution in <2 ms,
    highlighting regions where pixels were propagated by video inpainting (ProPainter/VideoPainter)
    or stitched across warped boundaries (LivePortrait/MuseTalk).
    """

    def __init__(self, feat_channels: int = 32, radius: int = 2, temperature: float = 0.1) -> None:
        super().__init__()
        self.radius = radius
        self.temperature = temperature
        self.num_neighbors = (2 * radius + 1) ** 2
        # Fine (1/4-res) residual vector + fine (fwd/bwd err, ent) + coarse (1/8-res) (fwd/bwd err, ent)
        # Coarse 1/8-res doubles effective pixel search radius to handle 4 fps head/camera motion.
        self.out_channels = feat_channels + 8

    def _directional_warp_residual(
        self, src: torch.Tensor, ref: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Warp `ref` toward `src` using local (2r+1)^2 patch inner products.

        Args:
            src: (N, C, H, W) L2-normalized features
            ref: (N, C, H, W) L2-normalized features
        Returns:
            diff_vec: (N, C, H, W), l2_err: (N, 1, H, W), entropy: (N, 1, H, W)
        """
        n, c, h, w = src.shape
        k = 2 * self.radius + 1
        # Unfold ref into local neighborhood patches: (N, C * k^2, H * W)
        ref_unfold = F.unfold(ref, kernel_size=k, padding=self.radius)
        ref_unfold = ref_unfold.view(n, c, self.num_neighbors, h, w)

        # Correlation logits: (N, k^2, H, W)
        corr = (src.unsqueeze(2) * ref_unfold).sum(dim=1) / max(self.temperature, 1e-4)
        attn = F.softmax(corr, dim=1)

        #Normalized correlation entropy in [0, 1]
        log_attn = F.log_softmax(corr, dim=1)
        entropy = -(attn * log_attn).sum(dim=1, keepdim=True) / torch.log(
            torch.tensor(float(self.num_neighbors), device=src.device, dtype=src.dtype)
        )

        # Reconstruct src from ref neighborhood: (N, C, H, W)
        warped = (attn.unsqueeze(1) * ref_unfold).sum(dim=2)
        diff_vec = src - warped
        l2_err = torch.norm(diff_vec.float(), p=2, dim=1, keepdim=True).to(dtype=src.dtype)
        return diff_vec, l2_err, entropy

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Args:
            feat: (B, T, C, H, W) shallow spatial features at 1/4 resolution.
        Returns:
            motion_res: (B, T, C + 4, H, W)
        """
        b, t, c, h, w = feat.shape
        if t == 1:
            zeros = torch.zeros(b, 1, 8, h, w, device=feat.device, dtype=feat.dtype)
            return torch.cat([torch.zeros_like(feat), zeros], dim=2)

        norm_f = F.normalize(feat.float(), p=2, dim=2).to(dtype=feat.dtype)
        prev_f = torch.cat([norm_f[:, :1], norm_f[:, :-1]], dim=1)
        next_f = torch.cat([norm_f[:, 1:], norm_f[:, -1:]], dim=1)

        src_flat = rearrange(norm_f, "b t c h w -> (b t) c h w")
        prev_flat = rearrange(prev_f, "b t c h w -> (b t) c h w")
        next_flat = rearrange(next_f, "b t c h w -> (b t) c h w")

        diff_bwd, err_bwd, ent_bwd = self._directional_warp_residual(src_flat, prev_flat)
        diff_fwd, err_fwd, ent_fwd = self._directional_warp_residual(src_flat, next_flat)

        # Coarse 1/8-res correlation doubles effective pixel displacement reach for 4 fps videos
        if h >= 4 and w >= 4:
            src_c = F.normalize(F.avg_pool2d(src_flat, kernel_size=2, stride=2).float(), p=2, dim=1).to(dtype=feat.dtype)
            prev_c = F.normalize(F.avg_pool2d(prev_flat, kernel_size=2, stride=2).float(), p=2, dim=1).to(dtype=feat.dtype)
            next_c = F.normalize(F.avg_pool2d(next_flat, kernel_size=2, stride=2).float(), p=2, dim=1).to(dtype=feat.dtype)
            _, err_bwd_c, ent_bwd_c = self._directional_warp_residual(src_c, prev_c)
            _, err_fwd_c, ent_fwd_c = self._directional_warp_residual(src_c, next_c)
            coarse_stats = F.interpolate(
                torch.cat([err_fwd_c, err_bwd_c, ent_fwd_c, ent_bwd_c], dim=1),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
        else:
            coarse_stats = torch.cat([err_fwd, err_bwd, ent_fwd, ent_bwd], dim=1)

        bi_diff = 0.5 * (diff_bwd + diff_fwd)
        fused = torch.cat([bi_diff, err_fwd, err_bwd, ent_fwd, ent_bwd, coarse_stats], dim=1)
        return rearrange(fused, "(b t) c h w -> b t c h w", b=b, t=t)


class MotionNoiseResidualStem(nn.Module):
    """Extracts patch-aligned forensic residual tokens R^{MN} and 1/4-res boundary skip features."""

    def __init__(self, cfg: MNStemConfig, patch_size: int = 16) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_size = patch_size
        if patch_size < 4:
            raise ValueError("patch_size must be >= 4 for MN-Stem alignment.")

        self.bayar = BayarConv2d(3, cfg.bayar_channels, kernel_size=5)
        self.srm = SRMFilterBank()
        noise_in_ch = cfg.bayar_channels + 9

        # Downsample noiseprint + shallow RGB stream to H/4 x W/4
        self.noise_down = nn.Sequential(
            nn.Conv2d(noise_in_ch, cfg.shallow_feat_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, cfg.shallow_feat_channels),
            nn.GELU(),
            nn.Conv2d(cfg.shallow_feat_channels, cfg.shallow_feat_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, cfg.shallow_feat_channels),
            nn.GELU(),
        )
        self.rgb_shallow = nn.Sequential(
            nn.Conv2d(3, cfg.shallow_feat_channels, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, cfg.shallow_feat_channels),
            nn.GELU(),
            nn.Conv2d(cfg.shallow_feat_channels, cfg.shallow_feat_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, cfg.shallow_feat_channels),
            nn.GELU(),
        )

        self.motion_corr = LocalCostVolumeMotionResidual(
            feat_channels=cfg.shallow_feat_channels,
            radius=cfg.corr_radius,
            temperature=cfg.corr_temperature,
        )

        combined_qtr_ch = cfg.shallow_feat_channels + self.motion_corr.out_channels
        self.skip_proj = nn.Sequential(
            nn.Conv2d(combined_qtr_ch, cfg.out_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, cfg.out_dim // 2),
            nn.GELU(),
        )

        # Pool from H/4 -> H/patch_size (supports both patch_size=16 and patch_size=14 CLIP/DINOv2!)
        pool_stride = max(1, patch_size // 4)
        self.to_patch_tokens = nn.Sequential(
            nn.Conv2d(
                combined_qtr_ch,
                cfg.out_dim,
                kernel_size=pool_stride,
                stride=pool_stride,
                bias=False,
            ),
            nn.GroupNorm(8, cfg.out_dim),
            nn.GELU(),
        )
        # Explicit patch-level zero-DC noiseprint & motion-residual host-median contrast projection
        # Preserves inter-patch PRNU energy deficit & optical-flow smoothing contrast right from init
        # without per-token LayerNorm erasing magnitude contrast across patches!
        self.forensic_contrast_proj = nn.Linear(6, cfg.out_dim, bias=False)
        nn.init.orthogonal_(self.forensic_contrast_proj.weight)
        self.conv_res_scale = nn.Parameter(torch.full((1, 1, 1, cfg.out_dim), 0.15))
        self.out_gain = nn.Parameter(torch.ones(cfg.out_dim))

    @staticmethod
    def _clip_robust_z(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        """Standardize `(B, T, P, 1)` scalar map against clip-wide median & MAD/std (preserves outliers)."""
        b = x.shape[0]
        flat = x.float().reshape(b, -1, 1)
        med = flat.median(dim=1).values.view(b, 1, 1, 1)
        mad = (flat - med.view(b, 1, 1)).abs().median(dim=1).values.view(b, 1, 1, 1) * 1.4826
        std = flat.std(dim=1, unbiased=False).view(b, 1, 1, 1)
        scale = torch.maximum(mad, 0.25 * std).clamp(min=eps)
        return ((x.float() - med) / scale).clamp(-10.0, 10.0)

    def forward(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args:
            video: (B, T, 3, H, W)
        Returns:
            res_tokens: (B, T, P, out_dim) where P = (H/patch_size)*(W/patch_size)
            skip_qtr: (B*T, out_dim//2, H/4, W/4) high-res boundary skip feature map
        """
        b, t, _, h, w = video.shape
        frames = rearrange(video, "b t c h w -> (b t) c h w")

        bayar_raw = self.bayar(frames)
        srm_raw = self.srm(frames)
        noise_raw = torch.cat([bayar_raw, srm_raw], dim=1)
        noise_qtr = self.noise_down(noise_raw)  # (B*T, C_s, H/4, W/4)

        rgb_qtr = rearrange(self.rgb_shallow(frames), "(b t) c h w -> b t c h w", b=b, t=t)
        motion_qtr = self.motion_corr(rgb_qtr)
        motion_qtr_flat = rearrange(motion_qtr, "b t c h w -> (b t) c h w")

        fused_qtr = torch.cat([noise_qtr, motion_qtr_flat], dim=1)
        skip_qtr = self.skip_proj(fused_qtr)

        hp = h // self.patch_size
        wp = w // self.patch_size
        patch_grid = self.to_patch_tokens(fused_qtr)  # (B*T, out_dim, ~H/p, ~W/p)
        if patch_grid.shape[-2:] != (hp, wp):
            patch_grid = F.adaptive_avg_pool2d(patch_grid, output_size=(hp, wp))
        tokens = rearrange(patch_grid, "(b t) d hp wp -> b t (hp wp) d", b=b, t=t)

        # Compute patch-aligned zero-DC Bayar/SRM log-energy + fine/coarse motion error & entropy contrast
        p = self.patch_size
        bayar_e = F.avg_pool2d(bayar_raw.abs().mean(dim=1, keepdim=True), kernel_size=p, stride=p)
        srm_e = F.avg_pool2d(srm_raw.abs().mean(dim=1, keepdim=True), kernel_size=p, stride=p)
        bayar_log = torch.log1p(rearrange(bayar_e, "(b t) 1 hp wp -> b t (hp wp) 1", b=b, t=t).float())
        srm_log = torch.log1p(rearrange(srm_e, "(b t) 1 hp wp -> b t (hp wp) 1", b=b, t=t).float())

        # Last 8 channels of motion_qtr_flat are [err_fwd, err_bwd, ent_fwd, ent_bwd, c_err_f, c_err_b, c_ent_f, c_ent_b]
        m_stats = F.adaptive_avg_pool2d(motion_qtr_flat[:, -8:], output_size=(hp, wp))
        m_stats = rearrange(m_stats, "(b t) c hp wp -> b t (hp wp) c", b=b, t=t).float()
        fine_err = 0.5 * (m_stats[..., 0:1] + m_stats[..., 1:2])
        fine_ent = 0.5 * (m_stats[..., 2:3] + m_stats[..., 3:4])
        coarse_err = 0.5 * (m_stats[..., 4:5] + m_stats[..., 5:6])
        coarse_ent = 0.5 * (m_stats[..., 6:7] + m_stats[..., 7:8])

        contrast_feats = torch.cat(
            [
                self._clip_robust_z(bayar_log),
                self._clip_robust_z(srm_log),
                self._clip_robust_z(fine_err),
                self._clip_robust_z(fine_ent),
                self._clip_robust_z(coarse_err),
                self._clip_robust_z(coarse_ent),
            ],
            dim=-1,
        ).to(dtype=tokens.dtype)

        # Clip-wide channel RMS normalization (NOT per-token LayerNorm) preserves outlier patch norm!
        tok_rms = tokens.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-4).to(dtype=tokens.dtype)
        tokens_conv = (tokens / tok_rms) * self.conv_res_scale.to(dtype=tokens.dtype)
        tokens = (self.forensic_contrast_proj(contrast_feats) + tokens_conv) * self.out_gain.to(dtype=tokens.dtype)
        return tokens, skip_qtr
