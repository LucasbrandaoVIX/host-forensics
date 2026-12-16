"""On-the-fly GPU Multi-SBV v2 + Symmetric Real-World Video Perturbation Engine for HoST v6.5.

Key v6.5 upgrades over sbv_v6.py:
  1. Log-uniform localized spans [0.20 s, 1.50 s] (75%) + full-clip (25%, excluded from DIoU via has_local_bounds=0)
  2. Fixes v6 temporal bugs: causal lag (no torch.roll wrap-around at t=0) and full-rate 20 Hz VAE mouth synthesis
  3. 4 SBV families including Sharpness-Matched Seamless Diffusion Lip-Sync (AdaIN-matched variance & luminance)
     so the model cannot cheat via naive blur contrast (targets Diff2Lip & LatentSync)
  4. Consistent upper_face handling: untouched on mouth-only SBV, synthesized on full-face SBV (host_ring always untouched)
  5. Symmetric Online Real-World Perturbation Suite (full-clip & segment-level): Gaussian/Poisson/speckle/salt-pepper noise,
     Gaussian/motion blur, low-bitrate/chroma-4:2:0, brightness/contrast/WB, vignetting, camera shake, rolling shutter,
     plus benign webcam-denoise hard negatives.
"""
import math
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F


def _ensure_sbv_deps():
    fallback = Path("/tmp/venv_gen2025/lib/python3.11/site-packages")
    if fallback.is_dir() and str(fallback) not in sys.path:
        sys.path.append(str(fallback))


def _load_vae(model_id, device):
    _ensure_sbv_deps()
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(
        model_id, local_files_only=True, torch_dtype=torch.bfloat16
    )
    return vae.to(device).requires_grad_(False).eval()


def _causal_lag(clip, alpha_prev=0.15):
    """Causal temporal smoothing without wrapping t=-1 into t=0."""
    if clip.shape[0] <= 1:
        return clip
    prev = torch.cat([clip[:1], clip[:-1]], dim=0)
    return (1.0 - alpha_prev) * clip + alpha_prev * prev


def _match_local_stats(src, ref, mask=None):
    """Match per-channel mean & std of `src` to `ref` (AdaIN-style) so blending cannot be cheated by blur/gain."""
    if mask is not None and mask.sum() > 16.0:
        w = mask / mask.sum(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        mu_s = (src * w).sum(dim=(2, 3), keepdim=True)
        mu_r = (ref * w).sum(dim=(2, 3), keepdim=True)
        std_s = ((src - mu_s).square() * w).sum(dim=(2, 3), keepdim=True).clamp_min(1e-5).sqrt()
        std_r = ((ref - mu_r).square() * w).sum(dim=(2, 3), keepdim=True).clamp_min(1e-5).sqrt()
    else:
        mu_s = src.mean(dim=(2, 3), keepdim=True)
        mu_r = ref.mean(dim=(2, 3), keepdim=True)
        std_s = src.std(dim=(2, 3), unbiased=False, keepdim=True).clamp_min(1e-3)
        std_r = ref.std(dim=(2, 3), unbiased=False, keepdim=True).clamp_min(1e-3)
    matched = (src - mu_s) * (std_r / std_s).clamp(0.75, 1.35) + mu_r
    # Match high-frequency energy slightly so VAE smoothing does not leave an obvious blur shortcut
    hf_ref = ref - F.avg_pool2d(ref, 3, 1, 1)
    hf_src = matched - F.avg_pool2d(matched, 3, 1, 1)
    matched = matched + 0.35 * (hf_ref - hf_src)
    return matched.clamp(0.0, 1.0)


def _gaussian_blur_2d(x, sigma):
    """Fast separable Gaussian blur on (N, C, H, W) tensor in [0, 1]."""
    k = max(3, int(2 * round(2.0 * sigma) + 1))
    if k % 2 == 0:
        k += 1
    coords = torch.arange(k, device=x.device, dtype=x.dtype) - (k - 1) / 2.0
    g = torch.exp(-0.5 * (coords / max(sigma, 0.25)).square())
    g = g / g.sum()
    c = x.shape[1]
    kx = g.view(1, 1, 1, k).expand(c, 1, 1, k)
    ky = g.view(1, 1, k, 1).expand(c, 1, k, 1)
    pad = k // 2
    x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kx, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), ky, groups=c)
    return x


def _motion_blur_2d(x, ksize, vertical=False):
    c = x.shape[1]
    k = max(3, int(ksize) | 1)
    pad = k // 2
    if vertical:
        ker = torch.full((c, 1, k, 1), 1.0 / k, device=x.device, dtype=x.dtype)
        return F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), ker, groups=c)
    ker = torch.full((c, 1, 1, k), 1.0 / k, device=x.device, dtype=x.dtype)
    return F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), ker, groups=c)


class MultiFamilyVisualSBV65(nn.Module):
    """GPU Multi-SBV v2 + Symmetric Real-World Online Video Perturbation Engine."""

    def __init__(
        self,
        device="cuda",
        sbv_prob=0.35,
        perturb_prob=0.45,
        webcam_prob=0.12,
        ctx_size=320,
        load_vaes=True,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.sbv_prob = float(sbv_prob)
        self.perturb_prob = float(perturb_prob)
        self.webcam_prob = float(webcam_prob)
        self.ctx_size = int(ctx_size)
        self.patch_grid = self.ctx_size // 16
        self.vaes = {}
        if load_vaes:
            for name, repo in (
                ("sdxl", "madebyollin/sdxl-vae-fp16-fix"),
                ("sd15", "stabilityai/sd-vae-ft-mse"),
            ):
                try:
                    self.vaes[name] = _load_vae(repo, self.device)
                except Exception as exc:
                    print(f"[MultiSBV65] Warning: could not load {repo}: {exc}", flush=True)
            if not self.vaes:
                raise RuntimeError("No local VAE found for MultiFamilyVisualSBV65")

    @torch.no_grad()
    def _vae_reconstruct(self, vae, rgb_01, sigma_z, res=256):
        t_len, _, h, w = rgb_01.shape
        x = F.interpolate(rgb_01, size=(res, res), mode="bilinear", align_corners=False)
        x = (x * 2.0 - 1.0).to(torch.bfloat16)
        chunks = []
        shared_eps = None
        step = 16 if res <= 128 else 8
        for s in range(0, t_len, step):
            z = vae.encode(x[s:s + step]).latent_dist.mean
            if shared_eps is None:
                shared_eps = torch.randn((1, *z.shape[1:]), device=z.device, dtype=z.dtype)
            frame_eps = torch.randn_like(z)
            z_pert = z + sigma_z * (0.65 * shared_eps + 0.35 * frame_eps)
            dec = vae.decode(z_pert).sample
            chunks.append(((dec.float() + 1.0) * 0.5).clamp(0.0, 1.0))
        rec = torch.cat(chunks, dim=0)
        if rec.shape[-2:] != (h, w):
            rec = F.interpolate(rec, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        return rec

    @torch.no_grad()
    def _region_alpha(self, track_sub, mouth_only, size, rng):
        yy, xx = torch.meshgrid(
            torch.arange(size, device=self.device, dtype=torch.float32),
            torch.arange(size, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        if mouth_only:
            cx = track_sub[:, 4].view(-1, 1, 1)
            cy = track_sub[:, 5].view(-1, 1, 1)
            rx = (rng.uniform(0.26, 0.42) * track_sub[:, 2]).clamp(min=14.0).view(-1, 1, 1)
            ry = (rng.uniform(0.22, 0.36) * track_sub[:, 3]).clamp(min=12.0).view(-1, 1, 1)
        else:
            cx = track_sub[:, 0].view(-1, 1, 1)
            cy = track_sub[:, 1].view(-1, 1, 1)
            rx = (rng.uniform(0.42, 0.56) * track_sub[:, 2]).clamp(min=20.0).view(-1, 1, 1)
            ry = (rng.uniform(0.46, 0.58) * track_sub[:, 3]).clamp(min=22.0).view(-1, 1, 1)
        dist = ((xx.unsqueeze(0) - cx) / rx).square() + ((yy.unsqueeze(0) - cy) / ry).square()
        feather = rng.uniform(0.20, 0.45)
        return ((1.0 + 0.5 * feather - dist) / feather).clamp(0.0, 1.0).unsqueeze(1)

    @torch.no_grad()
    def _roi_alpha(self, size, rng):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, size, device=self.device),
            torch.linspace(-1.0, 1.0, size, device=self.device),
            indexing="ij",
        )
        rx = rng.uniform(0.58, 0.80)
        ry = rng.uniform(0.52, 0.74)
        dist = (xx / rx).square() + (yy / ry).square()
        return ((1.15 - dist) / 0.35).clamp(0.0, 1.0).view(1, 1, size, size)

    @torch.no_grad()
    def _affine_color_warp(self, clip_01, rng):
        t, _, h, w = clip_01.shape
        angle = math.radians(rng.uniform(-3.0, 3.0))
        sx = rng.uniform(0.95, 1.05)
        sy = rng.uniform(0.95, 1.05)
        tx = rng.uniform(-0.025, 0.025)
        ty = rng.uniform(-0.025, 0.025)
        ca, sa = math.cos(angle), math.sin(angle)
        theta = torch.tensor(
            [[sx * ca, -sy * sa, tx], [sx * sa, sy * ca, ty]],
            device=clip_01.device, dtype=torch.float32,
        ).unsqueeze(0).expand(t, -1, -1)
        grid = F.affine_grid(theta, clip_01.size(), align_corners=False)
        warped = F.grid_sample(clip_01, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if rng.random() < 0.65:
            scale = rng.uniform(0.55, 0.85)
            sh, sw = max(24, int(round(h * scale))), max(24, int(round(w * scale)))
            warped = F.interpolate(
                F.interpolate(warped, size=(sh, sw), mode="area"),
                size=(h, w), mode="bilinear", align_corners=False,
            )
        gain = torch.tensor([rng.uniform(0.94, 1.06) for _ in range(3)], device=clip_01.device).view(1, 3, 1, 1)
        bias = torch.tensor([rng.uniform(-0.025, 0.025) for _ in range(3)], device=clip_01.device).view(1, 3, 1, 1)
        return (warped * gain + bias).clamp(0.0, 1.0)

    @torch.no_grad()
    def _kinematic_warp(self, clip_01, rng):
        t, _, h, w = clip_01.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=clip_01.device),
            torch.linspace(-1.0, 1.0, w, device=clip_01.device),
            indexing="ij",
        )
        cycles = rng.uniform(1.0, 3.0)
        phase = torch.linspace(0.0, 2.0 * math.pi * cycles, t, device=clip_01.device)
        amp_y = rng.uniform(0.025, 0.065)
        amp_x = rng.uniform(0.012, 0.035)
        env = torch.exp(-1.8 * (xx.square() + yy.square())).unsqueeze(0)
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(t, -1, -1, -1).clone()
        grid[..., 0] = (grid[..., 0] + amp_x * torch.cos(phase).view(t, 1, 1) * env * xx).clamp(-1, 1)
        grid[..., 1] = (grid[..., 1] + amp_y * torch.sin(phase).view(t, 1, 1) * env * yy).clamp(-1, 1)
        out = F.grid_sample(clip_01, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if t > 2 and rng.random() < 0.45:
            out = _causal_lag(out, alpha_prev=0.14)
        return out.clamp(0.0, 1.0)

    @torch.no_grad()
    def _synth_roi(self, roi_u8, sel, family, vae, sigma_z, rng):
        out = roi_u8.clone()
        if sel.numel() == 0:
            return out
        size = roi_u8.shape[1]
        sub = roi_u8[sel].permute(0, 3, 1, 2).float() / 255.0
        vae_res = 128 if size >= 96 else 64
        if family in ("diff_match", "diff") and vae is not None:
            sub_in = self._kinematic_warp(sub, rng) if rng.random() < 0.50 else sub
            # Full-rate 20 Hz VAE reconstruction (eliminates v6's ::2 temporal blur shortcut!)
            rec = self._vae_reconstruct(vae, sub_in, sigma_z=sigma_z, res=vae_res)
            if family == "diff_match":
                rec = _match_local_stats(rec, sub)
        elif family == "warp":
            rec = self._affine_color_warp(sub, rng)
        else:
            rec = self._kinematic_warp(sub, rng)
            if vae is not None and rng.random() < 0.30:
                rec = _match_local_stats(self._vae_reconstruct(vae, rec, sigma_z=sigma_z * 0.6, res=vae_res), sub)
        alpha = self._roi_alpha(size, rng)
        blended = ((1.0 - alpha) * sub + alpha * rec).clamp(0.0, 1.0)
        out[sel] = (blended.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)
        return out

    @torch.no_grad()
    def _synthesize_visual(self, ctx_u8, mouth_u8, upper_u8, track, valid, t0, t1, family, rng):
        ctx_out = ctx_u8.clone()
        mouth_out = mouth_u8.clone()
        upper_out = upper_u8.clone()
        c_size = ctx_u8.shape[1]
        g_size = c_size // 16
        patch_mask = torch.zeros((16, g_size, g_size), device=self.device, dtype=torch.float32)

        mouth_only = (
            family == "diff_match"
            or (family == "diff" and rng.random() < 0.60)
            or (family == "kinematic" and rng.random() < 0.50)
        )
        vae_name = rng.choice(list(self.vaes.keys())) if self.vaes else None
        vae = self.vaes[vae_name] if vae_name else None
        sigma_z = rng.uniform(0.04, 0.14)

        # 1. Context frames overlapping [t0, t1]
        ctx_idx = torch.linspace(0, 79, 16, device=self.device).round().long()
        ctx_times = (ctx_idx.float() + 0.5) / 20.0
        ctx_sel = torch.nonzero((ctx_times >= t0) & (ctx_times < t1), as_tuple=False).flatten()
        if ctx_sel.numel() > 0:
            sub = ctx_u8[ctx_sel].permute(0, 3, 1, 2).float() / 255.0
            if family in ("diff_match", "diff") and vae is not None:
                rec = self._vae_reconstruct(vae, sub, sigma_z=sigma_z, res=min(256, c_size))
                if sub.shape[0] > 2 and rng.random() < 0.45:
                    rec = _causal_lag(rec, alpha_prev=0.15)
            elif family == "warp":
                rec = self._affine_color_warp(sub, rng)
            else:
                rec = self._kinematic_warp(sub, rng)
                if vae is not None and rng.random() < 0.35:
                    rec = self._vae_reconstruct(vae, rec, sigma_z=sigma_z * 0.6, res=min(256, c_size))

            alpha = self._region_alpha(track[ctx_sel], mouth_only=mouth_only, size=c_size, rng=rng)
            if family == "diff_match":
                rec = _match_local_stats(rec, sub, mask=alpha)
            blended = ((1.0 - alpha) * sub + alpha * rec).clamp(0.0, 1.0)
            ctx_out[ctx_sel] = (blended.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)
            pm = F.avg_pool2d(alpha, kernel_size=16, stride=16).squeeze(1)
            patch_mask[ctx_sel] = (pm > 0.15).float()

        # 2. Native-resolution 20 Hz ROIs overlapping [t0, t1]
        m_times = (torch.arange(80, device=self.device, dtype=torch.float32) + 0.5) / 20.0
        m_sel = torch.nonzero((m_times >= t0) & (m_times < t1) & valid, as_tuple=False).flatten()
        mouth_out = self._synth_roi(mouth_u8, m_sel, family, vae, sigma_z, rng)
        # On full-face SBV (swap/reenact), also synthesize upper_face while leaving host_ring pristine!
        if not mouth_only:
            upper_out = self._synth_roi(upper_u8, m_sel, family, vae, sigma_z, rng)

        return ctx_out, mouth_out, upper_out, patch_mask

    @torch.no_grad()
    def _apply_perturbation_to_tensor(self, tensor_2views, t_sel, ops, rng_seed):
        """Apply identical deterministic GPU degradations to BOTH paired views on selected frames."""
        if t_sel.numel() == 0:
            return
        # tensor_2views: (2, T, H, W, 3) uint8
        sub = tensor_2views[:, t_sel]  # (2, K, H, W, 3)
        n2, k, h, w, _ = sub.shape
        x = sub.reshape(n2 * k, h, w, 3).permute(0, 3, 1, 2).float() / 255.0
        gen = torch.Generator(device=x.device).manual_seed(rng_seed)

        for op_name, params in ops:
            if op_name == "gaussian_noise":
                sigma = params["sigma"]
                noise = torch.randn((1, k, 3, h, w), device=x.device, generator=gen).expand(n2, -1, -1, -1, -1)
                x = (x + sigma * noise.reshape(n2 * k, 3, h, w)).clamp(0.0, 1.0)
            elif op_name == "poisson_speckle":
                scale = params["scale"]
                noise = torch.randn((1, k, 3, h, w), device=x.device, generator=gen).expand(n2, -1, -1, -1, -1)
                x = (x + scale * x.clamp_min(0.05).sqrt() * noise.reshape(n2 * k, 3, h, w)).clamp(0.0, 1.0)
            elif op_name == "salt_pepper":
                p = params["prob"]
                u = torch.rand((1, k, 1, h, w), device=x.device, generator=gen).expand(n2, -1, 3, -1, -1).reshape(n2 * k, 3, h, w)
                x = torch.where(u < p * 0.5, torch.zeros_like(x), torch.where(u > 1.0 - p * 0.5, torch.ones_like(x), x))
            elif op_name == "gaussian_blur":
                x = _gaussian_blur_2d(x, sigma=params["sigma"]).clamp(0.0, 1.0)
            elif op_name == "motion_blur":
                x = _motion_blur_2d(x, ksize=params["ksize"], vertical=params["vertical"]).clamp(0.0, 1.0)
            elif op_name == "low_bitrate":
                factor = params["factor"]
                sh, sw = max(16, int(round(h * factor))), max(16, int(round(w * factor)))
                x = F.interpolate(F.interpolate(x, size=(sh, sw), mode="area"), size=(h, w), mode="bilinear", align_corners=False)
                # Mild 4:2:0 chroma smoothing + quantization
                luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                chroma = x - luma
                c_sm = F.interpolate(
                    F.interpolate(chroma, size=(max(8, h // 2), max(8, w // 2)), mode="area"),
                    size=(h, w), mode="bilinear", align_corners=False,
                )
                levels = params["levels"]
                x = (torch.round((luma + c_sm).clamp(0.0, 1.0) * levels) / levels).clamp(0.0, 1.0)
            elif op_name == "brightness_wb":
                gain = torch.tensor(params["gain"], device=x.device).view(1, 3, 1, 1)
                bias = torch.tensor(params["bias"], device=x.device).view(1, 3, 1, 1)
                x = (x * gain + bias).clamp(0.0, 1.0)
            elif op_name == "vignette":
                if h >= 200:  # Vignetting affects full context frame, not tiny centered mouth/ring crops
                    yy, xx = torch.meshgrid(
                        torch.linspace(-1.0, 1.0, h, device=x.device),
                        torch.linspace(-1.0, 1.0, w, device=x.device),
                        indexing="ij",
                    )
                    vig = (1.0 - params["strength"] * (xx.square() + yy.square())).clamp(0.35, 1.0)
                    x = (x * vig.view(1, 1, h, w)).clamp(0.0, 1.0)
            elif op_name == "shake_shutter":
                # Subtle camera shake + rolling shutter horizontal shear (identical across paired views!)
                tx = (torch.rand((1, k), device=x.device, generator=gen) * 2.0 - 1.0) * params["shift"]
                ty = (torch.rand((1, k), device=x.device, generator=gen) * 2.0 - 1.0) * params["shift"]
                shear = (torch.rand((1, k), device=x.device, generator=gen) * 2.0 - 1.0) * params["shear"]
                yy, xx = torch.meshgrid(
                    torch.linspace(-1.0, 1.0, h, device=x.device),
                    torch.linspace(-1.0, 1.0, w, device=x.device),
                    indexing="ij",
                )
                gx = (xx[None, None] + tx[:, :, None, None] + shear[:, :, None, None] * yy[None, None]).clamp(-1, 1)
                gy = (yy[None, None] + ty[:, :, None, None]).clamp(-1, 1)
                grid = torch.stack([gx, gy], dim=-1).expand(n2, -1, -1, -1, -1).reshape(n2 * k, h, w, 2)
                x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
            elif op_name == "webcam_denoise":
                # Benign webcam smoothing/sharpening proxy (immunizes against EngageNet/Celeb-DF webcam FAs)
                smooth = _gaussian_blur_2d(x, sigma=params["sigma"])
                detail = x - smooth
                # Edge-preserving soft-thresholding (smooths skin/flat texture, keeps strong background edges!)
                kept_edge = torch.sign(detail) * F.relu(detail.abs() - params["thresh"])
                x = (smooth + kept_edge).clamp(0.0, 1.0)

        out_u8 = (x.permute(0, 2, 3, 1).reshape(n2, k, h, w, 3) * 255.0).round().to(torch.uint8)
        tensor_2views[:, t_sel] = out_u8

    def _sample_perturb_ops(self, rng):
        pool = [
            "gaussian_noise", "poisson_speckle", "salt_pepper",
            "gaussian_blur", "motion_blur", "low_bitrate",
            "brightness_wb", "vignette", "shake_shutter",
        ]
        n_ops = rng.choice([1, 2, 2, 3])
        chosen = rng.sample(pool, n_ops)
        ops = []
        for name in chosen:
            if name == "gaussian_noise":
                ops.append((name, dict(sigma=rng.uniform(0.015, 0.065))))
            elif name == "poisson_speckle":
                ops.append((name, dict(scale=rng.uniform(0.02, 0.08))))
            elif name == "salt_pepper":
                ops.append((name, dict(prob=rng.uniform(0.001, 0.006))))
            elif name == "gaussian_blur":
                ops.append((name, dict(sigma=rng.uniform(0.45, 1.65))))
            elif name == "motion_blur":
                ops.append((name, dict(ksize=rng.choice([3, 5, 7]), vertical=rng.random() < 0.5)))
            elif name == "low_bitrate":
                ops.append((name, dict(factor=rng.uniform(0.48, 0.82), levels=rng.choice([24.0, 32.0, 48.0, 64.0]))))
            elif name == "brightness_wb":
                base = rng.uniform(0.80, 1.22)
                ops.append((name, dict(
                    gain=[base * rng.uniform(0.94, 1.06) for _ in range(3)],
                    bias=[rng.uniform(-0.07, 0.07) for _ in range(3)],
                )))
            elif name == "vignette":
                ops.append((name, dict(strength=rng.uniform(0.15, 0.45))))
            elif name == "shake_shutter":
                ops.append((name, dict(shift=rng.uniform(0.008, 0.025), shear=rng.uniform(0.005, 0.025))))
        return ops

    @torch.no_grad()
    def apply_batch(self, batch, step_seed):
        rng = random.Random(step_seed)
        n_pairs = batch["labels"].shape[0] // 2
        times = (torch.arange(80, device=self.device, dtype=torch.float32) + 0.5) / 20.0
        ctx_idx = torch.linspace(0, 79, 16, device=self.device).round().long()
        ctx_times = (ctx_idx.float() + 0.5) / 20.0

        for pi in range(n_pairs):
            i0, i1 = 2 * pi, 2 * pi + 1
            if batch["labels"][i0, 0].item() == 0 and rng.random() < self.sbv_prob:
                valid_v = batch["valid"][i0]
                dur_v = float(valid_v.sum().item()) / 20.0
                if dur_v >= 0.8:
                    # 75% localized log-uniform [0.20s, 1.50s] (fixes over-wide v6 bounds!), 25% full-clip
                    is_local = (rng.random() < 0.75) and (dur_v > 0.9)
                    if is_local:
                        hi_span = min(1.50, max(0.30, dur_v * 0.65))
                        span = math.exp(rng.uniform(math.log(0.20), math.log(hi_span)))
                        t0 = rng.uniform(0.0, max(0.0, dur_v - span))
                        t1 = min(dur_v, t0 + span)
                    else:
                        t0, t1 = 0.0, dur_v

                    r_fam = rng.random()
                    if r_fam < 0.30:
                        family = "diff_match"
                    elif r_fam < 0.55:
                        family = "diff"
                    elif r_fam < 0.80:
                        family = "warp"
                    else:
                        family = "kinematic"

                    for k in ("context", "track", "mouth", "upper_face", "host_ring", "visible", "valid"):
                        batch[k][i1].copy_(batch[k][i0])
                    batch["corpus_id"][i1] = batch["corpus_id"][i0]
                    batch["labels"][i1, 0] = 0.0
                    batch["labels"][i1, 1] = -1.0
                    batch["event"][i0, 0] = 0.0
                    batch["event"][i1, 0] = 0.0
                    batch["bounds"][i0, 0].zero_()
                    batch["bounds"][i1, 0].zero_()
                    batch["has_local_bounds"][i0] = 0.0
                    batch["has_local_bounds"][i1] = 0.0
                    batch["patch_mask"][i0].zero_()
                    batch["patch_mask"][i1].zero_()

                    mask_t = (times >= t0) & (times < t1) & valid_v
                    if mask_t.any():
                        c_new, m_new, u_new, pm = self._synthesize_visual(
                            batch["context"][i0], batch["mouth"][i0], batch["upper_face"][i0],
                            batch["track"][i0], batch["valid"][i0], t0, t1, family, rng,
                        )
                        batch["context"][i1] = c_new
                        batch["mouth"][i1] = m_new
                        batch["upper_face"][i1] = u_new
                        batch["labels"][i1, 0] = 1.0
                        batch["event"][i1, 0, mask_t] = 1.0
                        if is_local:
                            batch["bounds"][i1, 0, mask_t, 0] = times[mask_t] - t0
                            batch["bounds"][i1, 0, mask_t, 1] = t1 - times[mask_t]
                            batch["has_local_bounds"][i1] = 1.0
                        batch["patch_mask"][i1] = pm

            # Symmetric real-world online video perturbations (60% full-clip, 40% segment-level)
            if rng.random() < self.perturb_prob:
                ops = self._sample_perturb_ops(rng)
                if rng.random() < 0.40:
                    p_span = rng.uniform(0.5, 2.5)
                    pt0 = rng.uniform(0.0, max(0.0, 4.0 - p_span))
                    pt1 = min(4.0, pt0 + p_span)
                    c_sel = torch.nonzero((ctx_times >= pt0) & (ctx_times < pt1), as_tuple=False).flatten()
                    f_sel = torch.nonzero((times >= pt0) & (times < pt1), as_tuple=False).flatten()
                else:
                    c_sel = torch.arange(16, device=self.device)
                    f_sel = torch.arange(80, device=self.device)
                pseed = rng.getrandbits(31)
                self._apply_perturbation_to_tensor(batch["context"][i0:i1 + 1], c_sel, ops, pseed)
                self._apply_perturbation_to_tensor(batch["mouth"][i0:i1 + 1], f_sel, ops, pseed + 1)
                self._apply_perturbation_to_tensor(batch["upper_face"][i0:i1 + 1], f_sel, ops, pseed + 2)
                self._apply_perturbation_to_tensor(batch["host_ring"][i0:i1 + 1], f_sel, ops, pseed + 3)

            # Benign webcam-denoise hard-negative regularization (applied identically to both views)
            if rng.random() < self.webcam_prob:
                w_ops = [("webcam_denoise", dict(sigma=rng.uniform(0.7, 1.4), thresh=rng.uniform(0.03, 0.09)))]
                c_all = torch.arange(16, device=self.device)
                f_all = torch.arange(80, device=self.device)
                wseed = rng.getrandbits(31)
                self._apply_perturbation_to_tensor(batch["context"][i0:i1 + 1], c_all, w_ops, wseed)
                self._apply_perturbation_to_tensor(batch["mouth"][i0:i1 + 1], f_all, w_ops, wseed + 1)
                self._apply_perturbation_to_tensor(batch["upper_face"][i0:i1 + 1], f_all, w_ops, wseed + 2)
                self._apply_perturbation_to_tensor(batch["host_ring"][i0:i1 + 1], f_all, w_ops, wseed + 3)

        return batch
