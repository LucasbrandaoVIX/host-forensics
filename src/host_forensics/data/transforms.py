"""Compound Social-Media Degradation, Audio Recompression & Symmetric Laundering Pipeline.

Implements:
1. Physical `[0, 1]` pixel-space compound degradations (automatically un-normalizing/re-normalizing
   ImageNet-normalized clips so noise/quantization/chroma-subsampling match real RGB scale):
   multi-scale resize, 4:2:0 chroma subsampling + 8x8 block quantization proxy (H.264/JPEG),
   Gaussian/ISO sensor noise, contrast/gamma shifts, and screen-recapture Moire fringes.
2. Symmetric Restoration/VAE Laundering Simulator: applied with identical probability `p_launder` to
   BOTH pristine real clips and manipulated clips so neural enhancers (CodeFormer/GFPGAN/VAE round-trip)
   never become a trivial false-positive shortcut on authentic enhanced videos.
3. Lightweight Audio Degradation (gain jitter, band-limiting proxy for AAC/Opus, additive floor noise).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD


class CompoundDegradationAndLaundering(nn.Module):
    """Differentiable/GPU-friendly video degradation & symmetric laundering pipeline in physical [0, 1] space."""

    def __init__(
        self,
        degradation_prob: float = 0.50,
        symmetric_laundering_prob: float = 0.15,
        imagenet_normalized: bool = True,
    ) -> None:
        super().__init__()
        self.degradation_prob = degradation_prob
        self.symmetric_laundering_prob = symmetric_laundering_prob
        self.imagenet_normalized = imagenet_normalized
        self.register_buffer(
            "im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def _apply_codec_and_resize(self, frames: torch.Tensor) -> torch.Tensor:
        """Simulate social-media downscale/upscale, YUV 4:2:0 chroma subsampling & quantization in [0, 1]."""
        # frames: (T, 3, H, W) strictly in [0, 1]
        _, _, h, w = frames.shape
        scale = float(torch.empty(1, device=frames.device).uniform_(0.45, 0.85).item())
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        down = F.interpolate(frames, size=(nh, nw), mode="bilinear", align_corners=False)
        up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)

        # Simulate YUV 4:2:0 chroma subsampling (standard in H.264/H.265/VP9 social pipelines)
        r, g, b = up[:, 0:1], up[:, 1:2], up[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        chroma_hw = (max(8, h // 2), max(8, w // 2))
        cb_sub = F.interpolate(F.interpolate(cb, size=chroma_hw, mode="area"), size=(h, w), mode="bilinear", align_corners=False)
        cr_sub = F.interpolate(F.interpolate(cr, size=chroma_hw, mode="area"), size=(h, w), mode="bilinear", align_corners=False)
        r_out = y + 1.402 * cr_sub
        g_out = y - 0.344136 * cb_sub - 0.714136 * cr_sub
        b_out = y + 1.772 * cb_sub
        yuv_rgb = torch.cat([r_out, g_out, b_out], dim=1).clamp(0.0, 1.0)

        # Quantization step proxy (simulating CRF 26-38 bit-depth/DCT rounding on [0, 1])
        levels = float(torch.randint(24, 96, (1,), device=frames.device).item())
        quant = torch.round(yuv_rgb * levels) / levels

        # Subtle exposure / gamma shift mimicking platform tone-mapping
        gamma = float(torch.empty(1, device=frames.device).uniform_(0.88, 1.15).item())
        return quant.clamp(1e-5, 1.0).pow(gamma).clamp(0.0, 1.0)

    @torch.no_grad()
    def _apply_moire_or_iso_noise(self, frames: torch.Tensor) -> torch.Tensor:
        t, _, h, w = frames.shape
        sigma = float(torch.empty(1, device=frames.device).uniform_(0.005, 0.035).item())
        out = frames + torch.randn_like(frames) * sigma

        # 25% sub-chance of subtle Moire screen-recapture sinusoidal interference
        if float(torch.rand(1, device=frames.device).item()) < 0.25:
            yy = torch.linspace(0.0, 1.0, h, device=frames.device).view(1, 1, h, 1)
            xx = torch.linspace(0.0, 1.0, w, device=frames.device).view(1, 1, 1, w)
            freq = float(torch.empty(1, device=frames.device).uniform_(18.0, 45.0).item())
            theta = float(torch.empty(1, device=frames.device).uniform_(0.0, math.pi).item())
            fringe = torch.sin(2.0 * math.pi * freq * (xx * math.cos(theta) + yy * math.sin(theta)))
            out = out + 0.02 * fringe.expand(t, 3, h, w)
        return out.clamp(0.0, 1.0)

    @torch.no_grad()
    def _apply_symmetric_laundering_proxy(self, frames: torch.Tensor) -> torch.Tensor:
        """Simulate full-frame VAE / CodeFormer smoothing + unsharp high-frequency hallucination in [0, 1]."""
        _, _, h, w = frames.shape
        latent_hw = (max(16, h // 4), max(16, w // 4))
        bottleneck = F.interpolate(frames, size=latent_hw, mode="area")
        decoded = F.interpolate(bottleneck, size=(h, w), mode="bicubic", align_corners=False)
        high_freq = frames - F.avg_pool2d(frames, kernel_size=3, stride=1, padding=1)
        return (decoded + 0.35 * torch.tanh(high_freq * 3.0)).clamp(0.0, 1.0)

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """Apply stochastic degradations & symmetric laundering per clip.

        Args:
            video: (T, 3, H, W) or (B, T, 3, H, W)
        """
        is_batched = video.ndim == 5
        video_b = video if is_batched else video.unsqueeze(0)
        mean = self.im_mean.to(device=video_b.device, dtype=video_b.dtype)
        std = self.im_std.to(device=video_b.device, dtype=video_b.dtype)

        out_clips: list[torch.Tensor] = []
        for bi in range(video_b.shape[0]):
            clip = video_b[bi]
            do_launder = float(torch.rand(1, device=clip.device).item()) < self.symmetric_laundering_prob
            do_degrade = float(torch.rand(1, device=clip.device).item()) < self.degradation_prob
            if not (do_launder or do_degrade):
                out_clips.append(clip)
                continue

            if self.imagenet_normalized:
                clip = (clip * std + mean).clamp(0.0, 1.0)
            # Symmetric laundering applied BEFORE social transcoding (realistic attacker order)
            if do_launder:
                clip = self._apply_symmetric_laundering_proxy(clip)
            if do_degrade:
                clip = self._apply_codec_and_resize(clip)
                clip = self._apply_moire_or_iso_noise(clip)
            if self.imagenet_normalized:
                clip = (clip - mean) / std
            out_clips.append(clip)

        stacked = torch.stack(out_clips, dim=0)
        return stacked if is_batched else stacked.squeeze(0)


class AudioDegradation(nn.Module):
    """Stochastic acoustic degradation simulating AAC/Opus band-limiting, gain shift & room floor noise."""

    def __init__(self, degradation_prob: float = 0.40) -> None:
        super().__init__()
        self.degradation_prob = degradation_prob

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Args: waveform of shape (L_a,)"""
        if float(torch.rand(1, device=waveform.device).item()) >= self.degradation_prob:
            return waveform
        out = waveform.clone()
        # Random gain scaling
        gain = float(torch.empty(1, device=out.device).uniform_(0.65, 1.35).item())
        out = out * gain
        # 50% chance of low-pass smoothing (simulating low-bitrate AAC/Opus cutoff)
        if float(torch.rand(1, device=out.device).item()) < 0.50 and out.numel() >= 5:
            out = F.avg_pool1d(out.view(1, 1, -1), kernel_size=3, stride=1, padding=1).view(-1)
        # Additive Gaussian room/codec floor noise
        snr_sigma = float(torch.empty(1, device=out.device).uniform_(0.001, 0.012).item())
        out = out + torch.randn_like(out) * snr_sigma
        return out.clamp(-1.0, 1.0)


class SelfBlendedVideoAug(nn.Module):
    """Generator-agnostic Self-Blended Video (SBV/SBI) pseudo-fake synthesizer on authentic clips.

    Synthesizes realistic localized facial/central manipulations directly from authentic real videos
    with exact pixel-level masks, covering three universal manipulation signatures:
      0. Face-swap seam proxy: subtle affine warp + RGB color/exposure shift + feathered oval blend
      1. Diffusion/reenactment proxy: latent 3D-VAE spatial bottleneck + temporal frame jitter
      2. Object-removal / smoothing proxy: color-matched Gaussian/box smoothing + temporal propagation
    """

    def __init__(self, prob: float = 0.25, imagenet_normalized: bool = True) -> None:
        super().__init__()
        self.prob = prob
        self.imagenet_normalized = imagenet_normalized
        self.register_buffer(
            "im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Args:
            video: (T, 3, H, W) authentic clip
        Returns:
            (video_out, mask_out (T, H, W), applied_bool)
        """
        t, _, h, w = video.shape
        if float(torch.rand(1).item()) >= self.prob:
            return video, torch.zeros(t, h, w, dtype=torch.float32), False

        mean = self.im_mean.to(device=video.device, dtype=video.dtype)
        std = self.im_std.to(device=video.device, dtype=video.dtype)
        clip = (video * std + mean).clamp(0.0, 1.0) if self.imagenet_normalized else video.clone()

        # Sample realistic central/facial elliptical region (~16-28% of frame area)
        cy = float(torch.empty(1).uniform_(0.36, 0.56).item()) * h
        cx = float(torch.empty(1).uniform_(0.40, 0.60).item()) * w
        ry = float(torch.empty(1).uniform_(0.22, 0.34).item()) * h
        rx = float(torch.empty(1).uniform_(0.18, 0.28).item()) * w
        yy, xx = torch.meshgrid(
            torch.arange(h, device=clip.device, dtype=torch.float32),
            torch.arange(w, device=clip.device, dtype=torch.float32),
            indexing="ij",
        )
        dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        feather = float(torch.empty(1).uniform_(0.18, 0.40).item())
        soft_alpha = ((1.0 + 0.5 * feather - dist) / max(feather, 0.05)).clamp(0.0, 1.0)
        binary_mask = (dist <= 1.0).float()

        mode = int(torch.randint(0, 3, (1,)).item())
        if mode == 0:
            # Mode 0: Affine micro-warp + slight color/contrast mismatch + resampling blur (Swap/SBI)
            angle = float(torch.empty(1).uniform_(-0.045, 0.045).item())
            scale_w = float(torch.empty(1).uniform_(0.95, 1.05).item())
            tx = float(torch.empty(1).uniform_(-0.025, 0.025).item())
            ty = float(torch.empty(1).uniform_(-0.025, 0.025).item())
            ca, sa = math.cos(angle) * scale_w, math.sin(angle) * scale_w
            theta = torch.tensor([[ca, -sa, tx], [sa, ca, ty]], device=clip.device, dtype=torch.float32)
            grid = F.affine_grid(theta.unsqueeze(0).expand(t, -1, -1), clip.size(), align_corners=False)
            src = F.grid_sample(clip, grid, mode="bilinear", padding_mode="border", align_corners=False)
            c_gain = torch.empty(1, 3, 1, 1, device=clip.device).uniform_(0.90, 1.10)
            c_bias = torch.empty(1, 3, 1, 1, device=clip.device).uniform_(-0.04, 0.04)
            src = (src * c_gain + c_bias).clamp(0.0, 1.0)
            if float(torch.rand(1).item()) < 0.6:
                src = F.avg_pool2d(src, kernel_size=3, stride=1, padding=1)
        elif mode == 1:
            # Mode 1: VAE bottleneck + micro temporal phase jitter (Diffusion Swap / Reenactment / Lip-Sync)
            bn = F.interpolate(clip, size=(max(16, h // 3), max(16, w // 3)), mode="area")
            src = F.interpolate(bn, size=(h, w), mode="bicubic", align_corners=False)
            if t > 2:
                # Subtle temporal roll/mix mimicking diffusion temporal-window smoothing
                src = 0.75 * src + 0.25 * torch.roll(src, shifts=1, dims=0)
            src = (src + 0.012 * torch.randn_like(src)).clamp(0.0, 1.0)
        else:
            # Mode 2: Color-matched noise-suppressed inpainting / smoothing (Object Removal)
            src = F.avg_pool2d(clip, kernel_size=7, stride=1, padding=3)
            if t > 1:
                src = 0.65 * src + 0.35 * torch.roll(src, shifts=1, dims=0)

        alpha_4d = soft_alpha.view(1, 1, h, w)
        blended = ((1.0 - alpha_4d) * clip + alpha_4d * src).clamp(0.0, 1.0)
        mask_out = binary_mask.view(1, h, w).expand(t, h, w).clone()
        if self.imagenet_normalized:
            blended = (blended - mean) / std
        return blended, mask_out, True


class KinematicDiffSBVAug(nn.Module):
    """HoST-MoE v4 Generator-Agnostic Kinematic & Localized-Splice Self-Blended Video Synthesizer.

    Synthesizes four modern manipulation families strictly on authentic videos (100% zero-shot wrt
    all test generators!) with exact spatio-temporal pixel masks AND temporal intervals:
      0. Localized Mouth/Lip-Sync Proxy (time-varying jaw/mouth warp + bottleneck, full or 1s splice)
      1. Implicit-Keypoint Portrait Reenactment Proxy (time-varying non-rigid 2D warp + diffusion rollout)
      2. Modern Face-Swap Proxy (feathered face oval + affine/color/resampling shift)
      3. Object-Removal / Inpainting Proxy (PRNU-suppressed smooth flow propagation)
    """

    def __init__(self, prob: float = 0.35, imagenet_normalized: bool = True) -> None:
        super().__init__()
        self.prob = prob
        self.imagenet_normalized = imagenet_normalized
        self.register_buffer(
            "im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def forward(
        self, video: torch.Tensor, duration_sec: float = 2.0
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[float, float]], bool]:
        """Returns `(video_out, mask_out (T, H, W), intervals, applied_bool)`."""
        t, _, h, w = video.shape
        if float(torch.rand(1).item()) >= self.prob:
            return video, torch.zeros(t, h, w, dtype=torch.float32), [], False

        mean = self.im_mean.to(device=video.device, dtype=video.dtype)
        std = self.im_std.to(device=video.device, dtype=video.dtype)
        clip = (video * std + mean).clamp(0.0, 1.0) if self.imagenet_normalized else video.clone()

        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=clip.device, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, w, device=clip.device, dtype=torch.float32),
            indexing="ij",
        )
        mode = int(torch.randint(0, 4, (1,)).item())

        # Temporal window: 40% localized splice (mimicking 0.8-1.5s lip-sync/splice), 60% full clip
        t_mask = torch.ones(t, device=clip.device, dtype=torch.float32)
        t_start_idx, t_end_idx = 0, t
        if mode in (0, 1) and t >= 6 and float(torch.rand(1).item()) < 0.45:
            win_len = int(torch.randint(max(2, t // 4), max(3, (2 * t) // 3), (1,)).item())
            t_start_idx = int(torch.randint(0, t - win_len + 1, (1,)).item())
            t_end_idx = t_start_idx + win_len
            t_mask = torch.zeros(t, device=clip.device, dtype=torch.float32)
            t_mask[t_start_idx:t_end_idx] = 1.0

        if mode == 0:
            # Mode 0: Localized Mouth/Jaw Lip-Sync Proxy (time-varying jaw/lip deformation + latent blur)
            cy = float(torch.empty(1).uniform_(0.10, 0.42).item())
            cx = float(torch.empty(1).uniform_(-0.14, 0.14).item())
            ry = float(torch.empty(1).uniform_(0.16, 0.28).item())
            rx = float(torch.empty(1).uniform_(0.20, 0.34).item())
            dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
            soft_alpha = ((1.18 - dist) / 0.36).clamp(0.0, 1.0)
            binary_mask = (dist <= 1.0).float()

            # Per-frame oscillating vertical mouth warp (simulates synthetic lip articulation)
            phase = torch.linspace(0.0, 2.0 * math.pi * float(torch.empty(1).uniform_(1.0, 2.5).item()), t, device=clip.device)
            amp = float(torch.empty(1).uniform_(0.025, 0.065).item())
            base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(t, -1, -1, -1).clone()
            gauss_env = torch.exp(-0.5 * dist).unsqueeze(0)  # (1, H, W)
            dy = (amp * torch.sin(phase).view(t, 1, 1) * gauss_env * (yy - cy).unsqueeze(0))
            dx = (0.4 * amp * torch.cos(phase).view(t, 1, 1) * gauss_env * (xx - cx).unsqueeze(0))
            base_grid[..., 0] = (base_grid[..., 0] + dx).clamp(-1.0, 1.0)
            base_grid[..., 1] = (base_grid[..., 1] + dy).clamp(-1.0, 1.0)
            src = F.grid_sample(clip, base_grid, mode="bilinear", padding_mode="border", align_corners=False)
            # Latent diffusion mouth bottleneck + slight temporal smoothing
            bn = F.interpolate(src, size=(max(16, h // 3), max(16, w // 3)), mode="area")
            src = F.interpolate(bn, size=(h, w), mode="bicubic", align_corners=False)
            if t > 2:
                src = 0.78 * src + 0.22 * torch.roll(src, shifts=1, dims=0)
            src = (src + 0.008 * torch.randn_like(src)).clamp(0.0, 1.0)

        elif mode == 1:
            # Mode 1: Implicit-Keypoint Portrait Reenactment Proxy (non-rigid smooth facial flow + diffusion jitter)
            cy = float(torch.empty(1).uniform_(-0.22, 0.14).item())
            cx = float(torch.empty(1).uniform_(-0.16, 0.16).item())
            ry = float(torch.empty(1).uniform_(0.42, 0.65).item())
            rx = float(torch.empty(1).uniform_(0.36, 0.56).item())
            dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
            soft_alpha = ((1.20 - dist) / 0.40).clamp(0.0, 1.0)
            binary_mask = (dist <= 1.0).float()

            phase = torch.linspace(0.0, 2.0 * math.pi, t, device=clip.device)
            amp = float(torch.empty(1).uniform_(0.015, 0.045).item())
            base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(t, -1, -1, -1).clone()
            env = torch.exp(-0.4 * dist).unsqueeze(0)
            base_grid[..., 0] = (base_grid[..., 0] + amp * torch.sin(phase + 0.7).view(t, 1, 1) * env * torch.sin(2.5 * yy).unsqueeze(0)).clamp(-1.0, 1.0)
            base_grid[..., 1] = (base_grid[..., 1] + amp * torch.cos(phase).view(t, 1, 1) * env * torch.cos(2.5 * xx).unsqueeze(0)).clamp(-1.0, 1.0)
            src = F.grid_sample(clip, base_grid, mode="bilinear", padding_mode="border", align_corners=False)
            bn = F.interpolate(src, size=(max(16, h // 3), max(16, w // 3)), mode="area")
            src = F.interpolate(bn, size=(h, w), mode="bicubic", align_corners=False)
            if t > 2:
                src = 0.72 * src + 0.28 * torch.roll(src, shifts=1, dims=0)
            src = (src + 0.010 * torch.randn_like(src)).clamp(0.0, 1.0)

        elif mode == 2:
            # Mode 2: Neural Face Swap Proxy (affine seam + color/exposure mismatch)
            cy = float(torch.empty(1).uniform_(-0.22, 0.14).item())
            cx = float(torch.empty(1).uniform_(-0.18, 0.18).item())
            ry = float(torch.empty(1).uniform_(0.40, 0.62).item())
            rx = float(torch.empty(1).uniform_(0.32, 0.52).item())
            dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
            soft_alpha = ((1.15 - dist) / 0.30).clamp(0.0, 1.0)
            binary_mask = (dist <= 1.0).float()

            angle = float(torch.empty(1).uniform_(-0.04, 0.04).item())
            scale_w = float(torch.empty(1).uniform_(0.95, 1.05).item())
            tx = float(torch.empty(1).uniform_(-0.025, 0.025).item())
            ty = float(torch.empty(1).uniform_(-0.025, 0.025).item())
            ca, sa = math.cos(angle) * scale_w, math.sin(angle) * scale_w
            theta = torch.tensor([[ca, -sa, tx], [sa, ca, ty]], device=clip.device, dtype=torch.float32)
            grid = F.affine_grid(theta.unsqueeze(0).expand(t, -1, -1), clip.size(), align_corners=False)
            src = F.grid_sample(clip, grid, mode="bilinear", padding_mode="border", align_corners=False)
            c_gain = torch.empty(1, 3, 1, 1, device=clip.device).uniform_(0.90, 1.10)
            c_bias = torch.empty(1, 3, 1, 1, device=clip.device).uniform_(-0.035, 0.035)
            src = (src * c_gain + c_bias).clamp(0.0, 1.0)
            if float(torch.rand(1).item()) < 0.6:
                src = F.avg_pool2d(src, kernel_size=3, stride=1, padding=1)

        else:
            # Mode 3: Flow-Guided Object Removal / PRNU-Suppressed Inpainting Proxy
            cy = float(torch.empty(1).uniform_(-0.45, 0.45).item())
            cx = float(torch.empty(1).uniform_(-0.45, 0.45).item())
            ry = float(torch.empty(1).uniform_(0.22, 0.42).item())
            rx = float(torch.empty(1).uniform_(0.22, 0.42).item())
            dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
            soft_alpha = ((1.18 - dist) / 0.36).clamp(0.0, 1.0)
            binary_mask = (dist <= 1.0).float()
            src = F.avg_pool2d(clip, kernel_size=7, stride=1, padding=3)
            if t > 1:
                src = 0.65 * src + 0.35 * torch.roll(src, shifts=1, dims=0)

        alpha_4d = soft_alpha.view(1, 1, h, w) * t_mask.view(t, 1, 1, 1)
        blended = ((1.0 - alpha_4d) * clip + alpha_4d * src).clamp(0.0, 1.0)
        mask_out = binary_mask.view(1, h, w) * t_mask.view(t, 1, 1)

        s_sec = duration_sec * (float(t_start_idx) / float(max(t, 1)))
        e_sec = duration_sec * (float(t_end_idx) / float(max(t, 1)))
        intervals = [(s_sec, e_sec)]

        if self.imagenet_normalized:
            blended = (blended - mean) / std
        return blended, mask_out, intervals, True
