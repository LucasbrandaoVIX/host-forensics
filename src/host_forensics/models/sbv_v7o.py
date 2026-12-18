"""Universal GPU Omni-SBV + Symmetric Video Perturbation Engine for HoST v7o (OmniHost).

Design principles:
  - Zero face/mouth lock-in: synthesizes manipulations across 4 general spatial geometries
    (motion-guided active region, arbitrary free-form organic blobs, large foreground patches,
    and full-frame redraws) and log-uniform temporal spans [0.25 s, 2.0 s] (70%) + full-clip (30%).
  - 4 manipulation families: sharpness-matched diffusion (SDXL / SD1.5 VAE), raw diffusion VAE,
    non-rigid kinematic warp, and affine/re-lighting seam blend.
  - Exact ground-truth (T, 20, 20) spatial patch masks and exact [t0, t1] temporal bounds.
  - Symmetric online real-world degradations (noise, blur, low-bitrate 4:2:0, WB, vignette,
    shake/shutter, webcam skin-smoothing) + benign temporal exposure/defocus hard negatives.
"""
import math
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

from host_forensics.data.v7o import CLIP_DUR, FPS, IMG_SIZE, MAX_INTERVALS, PATCH_GRID, PATCH_SIZE, T_FRAMES


def _ensure_sbv_deps():
    fallback = Path("/tmp/venv_gen2025/lib/python3.11/site-packages")
    if fallback.is_dir() and str(fallback) not in sys.path:
        sys.path.append(str(fallback))


def _load_vae(model_id: str, device: torch.device):
    _ensure_sbv_deps()
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(model_id, local_files_only=True, torch_dtype=torch.bfloat16)
    return vae.to(device).requires_grad_(False).eval()


def _causal_lag(clip: torch.Tensor, alpha_prev: float = 0.16) -> torch.Tensor:
    if clip.shape[0] <= 1:
        return clip
    prev = torch.cat([clip[:1], clip[:-1]], dim=0)
    return (1.0 - alpha_prev) * clip + alpha_prev * prev


def _match_local_stats(src: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """AdaIN-style mean/std + mild high-frequency energy matching to eliminate trivial blur shortcuts."""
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
    hf_ref = ref - F.avg_pool2d(ref, 3, 1, 1)
    hf_src = matched - F.avg_pool2d(matched, 3, 1, 1)
    return (matched + 0.35 * (hf_ref - hf_src)).clamp(0.0, 1.0)


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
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


def _motion_blur_2d(x: torch.Tensor, ksize: int, vertical: bool = False) -> torch.Tensor:
    c = x.shape[1]
    k = max(3, int(ksize) | 1)
    pad = k // 2
    if vertical:
        ker = torch.full((c, 1, k, 1), 1.0 / k, device=x.device, dtype=x.dtype)
        return F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), ker, groups=c)
    ker = torch.full((c, 1, 1, k), 1.0 / k, device=x.device, dtype=x.dtype)
    return F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), ker, groups=c)


class OmniSBV(nn.Module):
    """Universal on-the-fly GPU manipulation & real-world degradation engine for OmniHost v7o."""

    def __init__(
        self,
        device="cuda",
        sbv_prob=0.35,
        real_host_sbv_prob=0.85,
        perturb_prob=0.45,
        webcam_prob=0.14,
        benign_shift_prob=0.12,
        img_size=IMG_SIZE,
        load_vaes=True,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.sbv_prob = float(sbv_prob)
        self.real_host_sbv_prob = float(real_host_sbv_prob)
        self.perturb_prob = float(perturb_prob)
        self.webcam_prob = float(webcam_prob)
        self.benign_shift_prob = float(benign_shift_prob)
        self.img_size = int(img_size)
        self.patch_grid = self.img_size // PATCH_SIZE
        self.vaes = {}
        if load_vaes:
            for name, repo in (
                ("sdxl", "madebyollin/sdxl-vae-fp16-fix"),
                ("sd15", "stabilityai/sd-vae-ft-mse"),
            ):
                try:
                    self.vaes[name] = _load_vae(repo, self.device)
                except Exception as exc:
                    print(f"[OmniSBV] Warning: could not load {repo}: {exc}", flush=True)
            if not self.vaes:
                raise RuntimeError("No local VAE available for OmniSBV")

    @torch.no_grad()
    def _vae_reconstruct(self, vae, rgb_01: torch.Tensor, sigma_z: float, res: int = 256) -> torch.Tensor:
        t_len, _, h, w = rgb_01.shape
        x = F.interpolate(rgb_01, size=(res, res), mode="bilinear", align_corners=False)
        x = (x * 2.0 - 1.0).to(torch.bfloat16)
        chunks = []
        shared_eps = None
        step = 12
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
    def _motion_center(self, sub_01: torch.Tensor, valid_sp: torch.Tensor) -> tuple[float, float]:
        """Estimate normalized (cx, cy) in [-1, 1]^2 of peak temporal motion inside valid_sp."""
        k, _, h, w = sub_01.shape
        if k < 2:
            return 0.0, 0.0
        gray = sub_01.mean(dim=1, keepdim=True)
        diff = (gray[1:] - gray[:-1]).abs().mean(dim=0, keepdim=True)  # (1, 1, H, W)
        pooled = F.avg_pool2d(diff, kernel_size=PATCH_SIZE, stride=PATCH_SIZE).squeeze(0).squeeze(0)
        pooled = pooled * valid_sp.float()
        if pooled.max() < 1e-4:
            return 0.0, 0.0
        idx = int(pooled.argmax().item())
        g = pooled.shape[0]
        gy, gx = idx // g, idx % g
        cx = (gx + 0.5) / float(g) * 2.0 - 1.0
        cy = (gy + 0.5) / float(g) * 2.0 - 1.0
        return cx, cy

    @torch.no_grad()
    def _sample_universal_mask(self, sub_01: torch.Tensor, valid_sp: torch.Tensor, rng: random.Random) -> torch.Tensor:
        """Sample a feathered spatial alpha mask (K, 1, H, W) across 4 content-agnostic geometries."""
        k, _, h, w = sub_01.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=self.device),
            torch.linspace(-1.0, 1.0, w, device=self.device),
            indexing="ij",
        )
        valid_pix = F.interpolate(valid_sp[None, None].float(), size=(h, w), mode="nearest")  # (1, 1, H, W)
        r = rng.random()

        if r < 0.35:
            # 1. Motion-guided active region (naturally lands on mouths, faces, hands, moving subjects)
            cx, cy = self._motion_center(sub_01, valid_sp)
            cx = max(-0.75, min(0.75, cx + rng.uniform(-0.12, 0.12)))
            cy = max(-0.75, min(0.75, cy + rng.uniform(-0.12, 0.12)))
            rx = rng.uniform(0.14, 0.34)
            ry = rng.uniform(0.14, 0.34)
            ang = rng.uniform(-0.5, 0.5)
            dx, dy = xx - cx, yy - cy
            u = dx * math.cos(ang) - dy * math.sin(ang)
            v = dx * math.sin(ang) + dy * math.cos(ang)
            dist = (u / rx).square() + (v / ry).square()
            feather = rng.uniform(0.20, 0.45)
            alpha = ((1.0 + 0.5 * feather - dist) / feather).clamp(0.0, 1.0)[None, None]
        elif r < 0.65:
            # 2. Free-form organic multi-blob mask anywhere in the scene (splicing/inpainting/object edit)
            n_blobs = rng.choice([1, 2, 2, 3])
            field = torch.zeros((h, w), device=self.device)
            # Pick a base center inside valid_sp
            v_idx = torch.nonzero(valid_sp, as_tuple=False)
            if v_idx.numel() > 0:
                pick = v_idx[rng.randrange(len(v_idx))]
                g = valid_sp.shape[0]
                bcx = (float(pick[1].item()) + 0.5) / g * 2.0 - 1.0
                bcy = (float(pick[0].item()) + 0.5) / g * 2.0 - 1.0
            else:
                bcx, bcy = rng.uniform(-0.55, 0.55), rng.uniform(-0.55, 0.55)
            for bi in range(n_blobs):
                cx = bcx + (0.0 if bi == 0 else rng.uniform(-0.22, 0.22))
                cy = bcy + (0.0 if bi == 0 else rng.uniform(-0.22, 0.22))
                rx = rng.uniform(0.12, 0.32)
                ry = rng.uniform(0.12, 0.32)
                ang = rng.uniform(-math.pi, math.pi)
                dx, dy = xx - cx, yy - cy
                u = dx * math.cos(ang) - dy * math.sin(ang)
                v = dx * math.sin(ang) + dy * math.cos(ang)
                field = field + torch.exp(-0.5 * ((u / rx).square() + (v / ry).square()))
            thresh = rng.uniform(0.42, 0.68)
            feather = rng.uniform(0.15, 0.35)
            alpha = ((field - thresh) / feather).clamp(0.0, 1.0)[None, None]
        elif r < 0.85:
            # 3. Large foreground subject / region (full-face or upper-body swap/reenactment)
            cx, cy = self._motion_center(sub_01, valid_sp)
            cx = max(-0.45, min(0.45, cx + rng.uniform(-0.15, 0.15)))
            cy = max(-0.45, min(0.45, cy + rng.uniform(-0.15, 0.15)))
            rx = rng.uniform(0.38, 0.68)
            ry = rng.uniform(0.42, 0.72)
            dist = ((xx - cx) / rx).square() + ((yy - cy) / ry).square()
            feather = rng.uniform(0.25, 0.50)
            alpha = ((1.0 + 0.5 * feather - dist) / feather).clamp(0.0, 1.0)[None, None]
        else:
            # 4. Full-frame generative redraw (teaches detection even with zero untouched spatial host!)
            alpha = torch.ones((1, 1, h, w), device=self.device)

        alpha = alpha * valid_pix
        # Fallback if mask landed barely inside valid_pix
        if alpha.mean() < 0.008:
            dist = (xx / 0.35).square() + (yy / 0.35).square()
            alpha = ((1.15 - dist) / 0.30).clamp(0.0, 1.0)[None, None] * valid_pix
        return alpha.expand(k, -1, -1, -1)

    @torch.no_grad()
    def _affine_color_warp(self, clip_01: torch.Tensor, rng: random.Random) -> torch.Tensor:
        t, _, h, w = clip_01.shape
        angle = math.radians(rng.uniform(-3.0, 3.0))
        sx, sy = rng.uniform(0.95, 1.05), rng.uniform(0.95, 1.05)
        tx, ty = rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025)
        ca, sa = math.cos(angle), math.sin(angle)
        theta = torch.tensor(
            [[sx * ca, -sy * sa, tx], [sx * sa, sy * ca, ty]],
            device=clip_01.device,
            dtype=torch.float32,
        ).unsqueeze(0).expand(t, -1, -1)
        grid = F.affine_grid(theta, clip_01.size(), align_corners=False)
        warped = F.grid_sample(clip_01, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if rng.random() < 0.65:
            scale = rng.uniform(0.55, 0.85)
            sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
            warped = F.interpolate(
                F.interpolate(warped, size=(sh, sw), mode="area"),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
        gain = torch.tensor([rng.uniform(0.92, 1.08) for _ in range(3)], device=clip_01.device).view(1, 3, 1, 1)
        bias = torch.tensor([rng.uniform(-0.03, 0.03) for _ in range(3)], device=clip_01.device).view(1, 3, 1, 1)
        return (warped * gain + bias).clamp(0.0, 1.0)

    @torch.no_grad()
    def _kinematic_warp(self, clip_01: torch.Tensor, rng: random.Random) -> torch.Tensor:
        t, _, h, w = clip_01.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=clip_01.device),
            torch.linspace(-1.0, 1.0, w, device=clip_01.device),
            indexing="ij",
        )
        cycles = rng.uniform(1.0, 3.0)
        phase = torch.linspace(0.0, 2.0 * math.pi * cycles, t, device=clip_01.device)
        amp_y, amp_x = rng.uniform(0.025, 0.065), rng.uniform(0.015, 0.04)
        env = torch.exp(-1.5 * (xx.square() + yy.square())).unsqueeze(0)
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(t, -1, -1, -1).clone()
        grid[..., 0] = (grid[..., 0] + amp_x * torch.cos(phase).view(t, 1, 1) * env * xx).clamp(-1, 1)
        grid[..., 1] = (grid[..., 1] + amp_y * torch.sin(phase).view(t, 1, 1) * env * yy).clamp(-1, 1)
        out = F.grid_sample(clip_01, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if t > 2 and rng.random() < 0.45:
            out = _causal_lag(out, alpha_prev=0.16)
        return out.clamp(0.0, 1.0)

    @torch.no_grad()
    def _synthesize_clip(self, frames_u8: torch.Tensor, valid_t: torch.Tensor, valid_sp: torch.Tensor, t0: float, t1: float, rng: random.Random):
        out = frames_u8.clone()
        g = self.patch_grid
        patch_mask = torch.zeros((T_FRAMES, g, g), device=self.device, dtype=torch.float32)

        times = (torch.arange(T_FRAMES, device=self.device, dtype=torch.float32) + 0.5) / float(FPS)
        sel = torch.nonzero((times >= t0) & (times < t1) & valid_t, as_tuple=False).flatten()
        if sel.numel() == 0:
            return out, patch_mask, sel

        sub = frames_u8[sel].permute(0, 3, 1, 2).float() / 255.0
        r_fam = rng.random()
        family = (
            "diff_match" if r_fam < 0.35 else
            "diff_raw" if r_fam < 0.60 else
            "kinematic" if r_fam < 0.80 else
            "color_warp"
        )
        vae_name = rng.choice(list(self.vaes.keys())) if self.vaes else None
        vae = self.vaes[vae_name] if vae_name else None
        sigma_z = rng.uniform(0.04, 0.14)

        alpha = self._sample_universal_mask(sub, valid_sp, rng)
        if family in ("diff_match", "diff_raw") and vae is not None:
            sub_in = self._kinematic_warp(sub, rng) if rng.random() < 0.35 else sub
            rec = self._vae_reconstruct(vae, sub_in, sigma_z=sigma_z, res=min(256, self.img_size))
            if sub.shape[0] > 2 and rng.random() < 0.40:
                rec = _causal_lag(rec, alpha_prev=0.16)
            if family == "diff_match":
                rec = _match_local_stats(rec, sub, mask=alpha)
        elif family == "kinematic":
            rec = self._kinematic_warp(sub, rng)
            if vae is not None and rng.random() < 0.35:
                rec = _match_local_stats(self._vae_reconstruct(vae, rec, sigma_z=sigma_z * 0.6, res=min(256, self.img_size)), sub, mask=alpha)
        else:
            rec = self._affine_color_warp(sub, rng)

        blended = ((1.0 - alpha) * sub + alpha * rec).clamp(0.0, 1.0)
        out[sel] = (blended.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)
        pm = F.avg_pool2d(alpha, kernel_size=PATCH_SIZE, stride=PATCH_SIZE).squeeze(1)
        patch_mask[sel] = (pm > 0.12).float() * valid_sp.float().unsqueeze(0)
        return out, patch_mask, sel

    @torch.no_grad()
    def _apply_ops(self, tensor_views: torch.Tensor, t_sel: torch.Tensor, ops: list, rng_seed: int):
        """Apply identical deterministic degradations to 1 or 2 views on selected frame indices."""
        if t_sel.numel() == 0:
            return
        sub = tensor_views[:, t_sel]
        n, k, h, w, _ = sub.shape
        x = sub.reshape(n * k, h, w, 3).permute(0, 3, 1, 2).float() / 255.0
        gen = torch.Generator(device=x.device).manual_seed(rng_seed)

        for op_name, params in ops:
            if op_name == "gaussian_noise":
                noise = torch.randn((1, k, 3, h, w), device=x.device, generator=gen).expand(n, -1, -1, -1, -1)
                x = (x + params["sigma"] * noise.reshape(n * k, 3, h, w)).clamp(0.0, 1.0)
            elif op_name == "poisson_speckle":
                noise = torch.randn((1, k, 3, h, w), device=x.device, generator=gen).expand(n, -1, -1, -1, -1)
                x = (x + params["scale"] * x.clamp_min(0.05).sqrt() * noise.reshape(n * k, 3, h, w)).clamp(0.0, 1.0)
            elif op_name == "salt_pepper":
                p = params["prob"]
                u = torch.rand((1, k, 1, h, w), device=x.device, generator=gen).expand(n, -1, 3, -1, -1).reshape(n * k, 3, h, w)
                x = torch.where(u < p * 0.5, torch.zeros_like(x), torch.where(u > 1.0 - p * 0.5, torch.ones_like(x), x))
            elif op_name == "gaussian_blur":
                x = _gaussian_blur_2d(x, sigma=params["sigma"]).clamp(0.0, 1.0)
            elif op_name == "motion_blur":
                x = _motion_blur_2d(x, ksize=params["ksize"], vertical=params["vertical"]).clamp(0.0, 1.0)
            elif op_name == "low_bitrate":
                factor = params["factor"]
                sh, sw = max(24, int(round(h * factor))), max(24, int(round(w * factor)))
                x = F.interpolate(F.interpolate(x, size=(sh, sw), mode="area"), size=(h, w), mode="bilinear", align_corners=False)
                luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                chroma = x - luma
                c_sm = F.interpolate(
                    F.interpolate(chroma, size=(max(12, h // 2), max(12, w // 2)), mode="area"),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )
                levels = params["levels"]
                x = (torch.round((luma + c_sm).clamp(0.0, 1.0) * levels) / levels).clamp(0.0, 1.0)
            elif op_name == "brightness_wb":
                gain = torch.tensor(params["gain"], device=x.device).view(1, 3, 1, 1)
                bias = torch.tensor(params["bias"], device=x.device).view(1, 3, 1, 1)
                x = (x * gain + bias).clamp(0.0, 1.0)
            elif op_name == "vignette":
                yy, xx = torch.meshgrid(
                    torch.linspace(-1.0, 1.0, h, device=x.device),
                    torch.linspace(-1.0, 1.0, w, device=x.device),
                    indexing="ij",
                )
                vig = (1.0 - params["strength"] * (xx.square() + yy.square())).clamp(0.35, 1.0)
                x = (x * vig.view(1, 1, h, w)).clamp(0.0, 1.0)
            elif op_name == "shake_shutter":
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
                grid = torch.stack([gx, gy], dim=-1).expand(n, -1, -1, -1, -1).reshape(n * k, h, w, 2)
                x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
            elif op_name == "webcam_denoise":
                smooth = _gaussian_blur_2d(x, sigma=params["sigma"])
                detail = x - smooth
                kept = torch.sign(detail) * F.relu(detail.abs() - params["thresh"])
                x = (smooth + kept).clamp(0.0, 1.0)

        tensor_views[:, t_sel] = (x.permute(0, 2, 3, 1).reshape(n, k, h, w, 3) * 255.0).round().to(torch.uint8)

    def _sample_perturb_ops(self, rng: random.Random) -> list:
        pool = [
            "gaussian_noise", "poisson_speckle", "salt_pepper",
            "gaussian_blur", "motion_blur", "low_bitrate",
            "brightness_wb", "vignette", "shake_shutter",
        ]
        chosen = rng.sample(pool, rng.choice([1, 2, 2, 3]))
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
    def apply_batch(self, batch: dict, step_seed: int) -> dict:
        rng = random.Random(step_seed)
        n_pairs = batch["label"].shape[0] // 2
        times = (torch.arange(T_FRAMES, device=self.device, dtype=torch.float32) + 0.5) / float(FPS)

        for pi in range(n_pairs):
            i0, i1 = 2 * pi, 2 * pi + 1
            both_real = (batch["label"][i0].item() == 0.0) and (batch["label"][i1].item() == 0.0)
            p_trig = self.real_host_sbv_prob if both_real else self.sbv_prob

            if batch["label"][i0].item() == 0.0 and rng.random() < p_trig:
                vt = batch["valid_t"][i0]
                dur_v = float(vt.sum().item()) / float(FPS)
                if dur_v >= 0.75:
                    is_local = (rng.random() < 0.70) and (dur_v > 0.95)
                    if is_local:
                        hi_span = min(2.0, max(0.35, dur_v * 0.65))
                        span = math.exp(rng.uniform(math.log(0.25), math.log(hi_span)))
                        t0 = rng.uniform(0.0, max(0.0, dur_v - span))
                        t1 = min(dur_v, t0 + span)
                    else:
                        t0, t1 = 0.0, dur_v

                    # Copy base real metadata/tensors into slot i1 cleanly
                    for k in ("frames", "valid_t", "valid_sp", "crop_box", "is_native_crop", "corpus_id"):
                        batch[k][i1].copy_(batch[k][i0])
                    batch["event"][i0].zero_()
                    batch["event"][i1].zero_()
                    batch["intervals"][i0].zero_()
                    batch["intervals"][i1].zero_()
                    batch["n_intervals"][i0] = 0
                    batch["n_intervals"][i1] = 0
                    batch["has_local_bounds"][i0] = 0.0
                    batch["has_local_bounds"][i1] = 0.0
                    batch["patch_mask"][i0].zero_()
                    batch["patch_mask"][i1].zero_()

                    f_new, pm, sel = self._synthesize_clip(
                        batch["frames"][i0], batch["valid_t"][i0], batch["valid_sp"][i0], t0, t1, rng
                    )
                    if sel.numel() > 0:
                        batch["frames"][i1] = f_new
                        batch["label"][i1] = 1.0
                        batch["event"][i1, sel] = 1.0
                        batch["patch_mask"][i1] = pm
                        if is_local:
                            batch["intervals"][i1, 0, 0] = t0
                            batch["intervals"][i1, 0, 1] = t1
                            batch["n_intervals"][i1] = 1
                            batch["has_local_bounds"][i1] = 1.0

            # Symmetric real-world perturbations applied identically to both views
            if rng.random() < self.perturb_prob:
                ops = self._sample_perturb_ops(rng)
                if rng.random() < 0.40:
                    p_span = rng.uniform(0.5, 2.5)
                    pt0 = rng.uniform(0.0, max(0.0, CLIP_DUR - p_span))
                    pt1 = min(CLIP_DUR, pt0 + p_span)
                    t_sel = torch.nonzero((times >= pt0) & (times < pt1), as_tuple=False).flatten()
                else:
                    t_sel = torch.arange(T_FRAMES, device=self.device)
                self._apply_ops(batch["frames"][i0:i1 + 1], t_sel, ops, rng.getrandbits(31))

            # Webcam edge-preserving skin-smoothing hard-negative regularization
            if rng.random() < self.webcam_prob:
                w_ops = [("webcam_denoise", dict(sigma=rng.uniform(0.7, 1.4), thresh=rng.uniform(0.03, 0.09)))]
                t_all = torch.arange(T_FRAMES, device=self.device)
                self._apply_ops(batch["frames"][i0:i1 + 1], t_all, w_ops, rng.getrandbits(31))

            # Benign camera auto-exposure / defocus shift on genuine view i0 only (still REAL -> label=0!)
            if batch["label"][i0].item() == 0.0 and rng.random() < self.benign_shift_prob:
                p_span = rng.uniform(0.5, 1.8)
                pt0 = rng.uniform(0.0, max(0.0, CLIP_DUR - p_span))
                pt1 = min(CLIP_DUR, pt0 + p_span)
                t_sel = torch.nonzero((times >= pt0) & (times < pt1), as_tuple=False).flatten()
                b_ops = (
                    [("brightness_wb", dict(
                        gain=[rng.uniform(0.86, 1.15) for _ in range(3)],
                        bias=[rng.uniform(-0.04, 0.04) for _ in range(3)],
                    ))]
                    if rng.random() < 0.5
                    else [("gaussian_blur", dict(sigma=rng.uniform(0.5, 1.2)))]
                )
                self._apply_ops(batch["frames"][i0:i0 + 1], t_sel, b_ops, rng.getrandbits(31))

        return batch
