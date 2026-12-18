"""On-the-fly GPU Multi-SBV v3 + Consistent Symmetric/Segment Perturbation Engine for HoST v6.6.

Key v6.6 fixes & upgrades over sbv_v65.py:
  1. Wider log-uniform localized spans [0.20 s, 2.20 s] (75%) + full-clip (25%), fixing v6.5's
     over-shortened Stress-25 predictions (0.48 s vs 1.10 s GT) while keeping sharp 0.25-0.35 s precision.
  2. Synchronized cross-stream SBV parameters: context, mouth, and upper_face share the SAME
     sampled transform parameters (angle, scale, gain, bias, cycles, VAE, sigma_z) instead of
     three independent random realizations.
  3. Face/mouth-centered kinematic warp: centers non-rigid deformation on the tracked mouth/face
     coordinates in context frames (fixes v6.5 bug that warped around image center (0, 0)).
  4. Sets `is_full_fake` accurately (0.0 for localized SBV, 1.0 for full-clip SBV) so the global
     hyperspherical head is never confused by brief localized edits.
  5. Stronger segment-level real-world perturbations (50% of perturbed pairs) with consistent
     deterministic operators across streams and scale-matched camera shake, immunizing the temporal
     branch against av1mpp_lrs3_perturbed and deeperforensics_perturbed false alarms.
"""
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from host_forensics.models.sbv_v65 import (
    _causal_lag,
    _gaussian_blur_2d,
    _load_vae,
    _match_local_stats,
    _motion_blur_2d,
)


class MultiFamilyVisualSBV66(nn.Module):
    """GPU Multi-SBV v3 + Consistent Symmetric & Segment-Level Perturbation Engine."""

    def __init__(
        self,
        device="cuda",
        sbv_prob=0.30,
        perturb_prob=0.50,
        segment_perturb_frac=0.50,
        webcam_prob=0.12,
        ctx_size=320,
        load_vaes=True,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.sbv_prob = float(sbv_prob)
        self.perturb_prob = float(perturb_prob)
        self.segment_perturb_frac = float(segment_perturb_frac)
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
                    print(f"[MultiSBV66] Warning: could not load {repo}: {exc}", flush=True)
            if not self.vaes:
                raise RuntimeError("No local VAE found for MultiFamilyVisualSBV66")

    @torch.no_grad()
    def _vae_reconstruct(self, vae, rgb_01, sigma_z, res=256, seed=0):
        t_len, _, h, w = rgb_01.shape
        x = F.interpolate(rgb_01, size=(res, res), mode="bilinear", align_corners=False)
        x = (x * 2.0 - 1.0).to(torch.bfloat16)
        gen = torch.Generator(device=x.device).manual_seed(int(seed))
        chunks = []
        shared_eps = None
        step = 16 if res <= 128 else 8
        for s in range(0, t_len, step):
            z = vae.encode(x[s:s + step]).latent_dist.mean
            if shared_eps is None:
                shared_eps = torch.randn((1, *z.shape[1:]), device=z.device, dtype=torch.float32, generator=gen).to(z.dtype)
            frame_eps = torch.randn(z.shape, device=z.device, dtype=torch.float32, generator=gen).to(z.dtype)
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
            rx = (rng.uniform(0.42, 0.54) * track_sub[:, 2]).clamp(min=20.0).view(-1, 1, 1)
            ry = (rng.uniform(0.46, 0.56) * track_sub[:, 3]).clamp(min=22.0).view(-1, 1, 1)
        dist = ((xx.unsqueeze(0) - cx) / rx).square() + ((yy.unsqueeze(0) - cy) / ry).square()
        feather = rng.uniform(0.20, 0.42)
        return ((1.0 + 0.5 * feather - dist) / feather).clamp(0.0, 1.0).unsqueeze(1)

    @torch.no_grad()
    def _roi_alpha(self, size, rx, ry):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, size, device=self.device),
            torch.linspace(-1.0, 1.0, size, device=self.device),
            indexing="ij",
        )
        dist = (xx / rx).square() + (yy / ry).square()
        return ((1.15 - dist) / 0.35).clamp(0.0, 1.0).view(1, 1, size, size)

    @torch.no_grad()
    def _sample_family_params(self, rng):
        return dict(
            angle=math.radians(rng.uniform(-3.5, 3.5)),
            sx=rng.uniform(0.94, 1.06),
            sy=rng.uniform(0.94, 1.06),
            tx=rng.uniform(-0.025, 0.025),
            ty=rng.uniform(-0.025, 0.025),
            do_downscale=(rng.random() < 0.70),
            down_scale=rng.uniform(0.50, 0.85),
            do_blur=(rng.random() < 0.45),
            blur_sigma=rng.uniform(0.4, 1.1),
            gain=[rng.uniform(0.92, 1.08) for _ in range(3)],
            bias=[rng.uniform(-0.03, 0.03) for _ in range(3)],
            cycles=rng.uniform(1.0, 3.0),
            amp_y=rng.uniform(0.025, 0.065),
            amp_x=rng.uniform(0.012, 0.035),
            do_lag=(rng.random() < 0.45),
            lag_alpha=rng.uniform(0.10, 0.20),
            roi_rx=rng.uniform(0.58, 0.80),
            roi_ry=rng.uniform(0.52, 0.74),
            kin_before_vae=(rng.random() < 0.45),
            vae_on_kin=(rng.random() < 0.35),
            vae_seed=rng.getrandbits(31),
        )

    @torch.no_grad()
    def _sbi_affine_color_warp(self, clip_01, p):
        t, _, h, w = clip_01.shape
        ca, sa = math.cos(p["angle"]), math.sin(p["angle"])
        theta = torch.tensor(
            [[p["sx"] * ca, -p["sy"] * sa, p["tx"]], [p["sx"] * sa, p["sy"] * ca, p["ty"]]],
            device=clip_01.device, dtype=torch.float32,
        ).unsqueeze(0).expand(t, -1, -1)
        grid = F.affine_grid(theta, clip_01.size(), align_corners=False)
        warped = F.grid_sample(clip_01, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if p["do_downscale"]:
            sh, sw = max(20, int(round(h * p["down_scale"]))), max(20, int(round(w * p["down_scale"])))
            warped = F.interpolate(
                F.interpolate(warped, size=(sh, sw), mode="area"),
                size=(h, w), mode="bilinear", align_corners=False,
            )
        if p["do_blur"]:
            warped = _gaussian_blur_2d(warped, sigma=p["blur_sigma"])
        gain = torch.tensor(p["gain"], device=clip_01.device, dtype=torch.float32).view(1, 3, 1, 1)
        bias = torch.tensor(p["bias"], device=clip_01.device, dtype=torch.float32).view(1, 3, 1, 1)
        return (warped * gain + bias).clamp(0.0, 1.0)

    @torch.no_grad()
    def _kinematic_warp(self, clip_01, p, centers_norm=None, radius_norm=0.75):
        """Non-rigid oscillating facial/mouth deformation centered on the tracked ROI."""
        t, _, h, w = clip_01.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=clip_01.device),
            torch.linspace(-1.0, 1.0, w, device=clip_01.device),
            indexing="ij",
        )
        phase = torch.linspace(0.0, 2.0 * math.pi * p["cycles"], t, device=clip_01.device)
        if centers_norm is not None:
            cx = centers_norm[:, 0].view(t, 1, 1)
            cy = centers_norm[:, 1].view(t, 1, 1)
        else:
            cx = torch.zeros((t, 1, 1), device=clip_01.device)
            cy = torch.zeros((t, 1, 1), device=clip_01.device)
        dx = xx.unsqueeze(0) - cx
        dy = yy.unsqueeze(0) - cy
        inv_r2 = 1.8 / max(radius_norm * radius_norm, 0.12)
        env = torch.exp(-inv_r2 * (dx.square() + dy.square()))
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(t, -1, -1, -1).clone()
        grid[..., 0] = (grid[..., 0] + p["amp_x"] * torch.cos(phase).view(t, 1, 1) * env * dx).clamp(-1.0, 1.0)
        grid[..., 1] = (grid[..., 1] + p["amp_y"] * torch.sin(phase).view(t, 1, 1) * env * dy).clamp(-1.0, 1.0)
        out = F.grid_sample(clip_01, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if t > 2 and p["do_lag"]:
            out = _causal_lag(out, alpha_prev=p["lag_alpha"])
        return out.clamp(0.0, 1.0)

    @torch.no_grad()
    def _synth_roi(self, roi_u8, sel, family, vae, sigma_z, p):
        out = roi_u8.clone()
        if sel.numel() == 0:
            return out
        size = roi_u8.shape[1]
        sub = roi_u8[sel].permute(0, 3, 1, 2).float() / 255.0
        vae_res = 128 if size >= 96 else 64
        if family in ("diff_match", "diff") and vae is not None:
            sub_in = self._kinematic_warp(sub, p, centers_norm=None, radius_norm=0.80) if p["kin_before_vae"] else sub
            rec = self._vae_reconstruct(vae, sub_in, sigma_z=sigma_z, res=vae_res, seed=p["vae_seed"])
            if sub.shape[0] > 2 and p["do_lag"]:
                rec = _causal_lag(rec, alpha_prev=p["lag_alpha"])
            if family == "diff_match":
                rec = _match_local_stats(rec, sub)
        elif family == "sbi_warp":
            rec = self._sbi_affine_color_warp(sub, p)
        else:
            rec = self._kinematic_warp(sub, p, centers_norm=None, radius_norm=0.80)
            if vae is not None and p["vae_on_kin"]:
                rec = _match_local_stats(
                    self._vae_reconstruct(vae, rec, sigma_z=sigma_z * 0.6, res=vae_res, seed=p["vae_seed"]),
                    sub,
                )
        alpha = self._roi_alpha(size, p["roi_rx"], p["roi_ry"])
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
            or (family == "kinematic" and rng.random() < 0.55)
        )
        vae_name = rng.choice(list(self.vaes.keys())) if self.vaes else None
        vae = self.vaes[vae_name] if vae_name else None
        sigma_z = rng.uniform(0.04, 0.14)
        p = self._sample_family_params(rng)

        # 1. Context frames overlapping [t0, t1]
        ctx_idx = torch.linspace(0, 79, 16, device=self.device).round().long()
        ctx_times = (ctx_idx.float() + 0.5) / 20.0
        ctx_sel = torch.nonzero((ctx_times >= t0) & (ctx_times < t1), as_tuple=False).flatten()
        if ctx_sel.numel() > 0:
            sub = ctx_u8[ctx_sel].permute(0, 3, 1, 2).float() / 255.0
            tr_sub = track[ctx_sel]
            # Tracked mouth or face center normalized to [-1, 1] for centered kinematic warp!
            if mouth_only:
                c_norm = torch.stack([
                    (tr_sub[:, 4] / float(c_size)) * 2.0 - 1.0,
                    (tr_sub[:, 5] / float(c_size)) * 2.0 - 1.0,
                ], dim=-1)
                rad_norm = float((tr_sub[:, 2].mean() / float(c_size)).clamp(0.15, 0.80))
            else:
                c_norm = torch.stack([
                    (tr_sub[:, 0] / float(c_size)) * 2.0 - 1.0,
                    (tr_sub[:, 1] / float(c_size)) * 2.0 - 1.0,
                ], dim=-1)
                rad_norm = float((tr_sub[:, 3].mean() / float(c_size)).clamp(0.25, 0.90))

            if family in ("diff_match", "diff") and vae is not None:
                sub_in = self._kinematic_warp(sub, p, centers_norm=c_norm, radius_norm=rad_norm) if p["kin_before_vae"] else sub
                rec = self._vae_reconstruct(vae, sub_in, sigma_z=sigma_z, res=min(256, c_size), seed=p["vae_seed"])
                if sub.shape[0] > 2 and p["do_lag"]:
                    rec = _causal_lag(rec, alpha_prev=p["lag_alpha"])
            elif family == "sbi_warp":
                rec = self._sbi_affine_color_warp(sub, p)
            else:
                rec = self._kinematic_warp(sub, p, centers_norm=c_norm, radius_norm=rad_norm)
                if vae is not None and p["vae_on_kin"]:
                    rec = self._vae_reconstruct(vae, rec, sigma_z=sigma_z * 0.6, res=min(256, c_size), seed=p["vae_seed"])

            alpha = self._region_alpha(tr_sub, mouth_only=mouth_only, size=c_size, rng=rng)
            if family == "diff_match":
                rec = _match_local_stats(rec, sub, mask=alpha)
            blended = ((1.0 - alpha) * sub + alpha * rec).clamp(0.0, 1.0)
            ctx_out[ctx_sel] = (blended.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)
            pm = F.avg_pool2d(alpha, kernel_size=16, stride=16).squeeze(1)
            patch_mask[ctx_sel] = (pm > 0.15).float()

        # 2. Native-resolution 20 Hz ROIs overlapping [t0, t1] using SAME params `p`
        m_times = (torch.arange(80, device=self.device, dtype=torch.float32) + 0.5) / 20.0
        m_sel = torch.nonzero((m_times >= t0) & (m_times < t1) & valid, as_tuple=False).flatten()
        mouth_out = self._synth_roi(mouth_u8, m_sel, family, vae, sigma_z, p)
        if not mouth_only:
            upper_out = self._synth_roi(upper_u8, m_sel, family, vae, sigma_z, p)

        return ctx_out, mouth_out, upper_out, patch_mask

    @torch.no_grad()
    def _apply_perturbation_to_tensor(self, tensor_2views, t_sel, ops, rng_seed, is_context=False):
        """Apply identical deterministic GPU degradations to BOTH paired views on selected frames."""
        if t_sel.numel() == 0:
            return
        sub = tensor_2views[:, t_sel]
        n2, k, h, w, _ = sub.shape
        x = sub.reshape(n2 * k, h, w, 3).permute(0, 3, 1, 2).float() / 255.0
        gen = torch.Generator(device=x.device).manual_seed(int(rng_seed))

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
                if is_context and h >= 200:
                    yy, xx = torch.meshgrid(
                        torch.linspace(-1.0, 1.0, h, device=x.device),
                        torch.linspace(-1.0, 1.0, w, device=x.device),
                        indexing="ij",
                    )
                    vig = (1.0 - params["strength"] * (xx.square() + yy.square())).clamp(0.35, 1.0)
                    x = (x * vig.view(1, 1, h, w)).clamp(0.0, 1.0)
            elif op_name == "shake_shutter":
                # Scale pixel shift consistently across 320 / 112 / 64 crops
                px_scale = 2.0 / float(max(h, 64))
                shift_norm = params["shift_px"] * px_scale
                shear_norm = params["shear"]
                tx = (torch.rand((1, k), device=x.device, generator=gen) * 2.0 - 1.0) * shift_norm
                ty = (torch.rand((1, k), device=x.device, generator=gen) * 2.0 - 1.0) * shift_norm
                shear = (torch.rand((1, k), device=x.device, generator=gen) * 2.0 - 1.0) * shear_norm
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
                smooth = _gaussian_blur_2d(x, sigma=params["sigma"])
                detail = x - smooth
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
                ops.append((name, dict(sigma=rng.uniform(0.015, 0.070))))
            elif name == "poisson_speckle":
                ops.append((name, dict(scale=rng.uniform(0.02, 0.085))))
            elif name == "salt_pepper":
                ops.append((name, dict(prob=rng.uniform(0.001, 0.006))))
            elif name == "gaussian_blur":
                ops.append((name, dict(sigma=rng.uniform(0.45, 1.75))))
            elif name == "motion_blur":
                ops.append((name, dict(ksize=rng.choice([3, 5, 7]), vertical=rng.random() < 0.5)))
            elif name == "low_bitrate":
                ops.append((name, dict(factor=rng.uniform(0.42, 0.82), levels=rng.choice([20.0, 28.0, 40.0, 64.0]))))
            elif name == "brightness_wb":
                base = rng.uniform(0.78, 1.24)
                ops.append((name, dict(
                    gain=[base * rng.uniform(0.93, 1.07) for _ in range(3)],
                    bias=[rng.uniform(-0.08, 0.08) for _ in range(3)],
                )))
            elif name == "vignette":
                ops.append((name, dict(strength=rng.uniform(0.15, 0.45))))
            elif name == "shake_shutter":
                ops.append((name, dict(shift_px=rng.uniform(1.0, 3.5), shear=rng.uniform(0.005, 0.022))))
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
            # Never overwrite an already-localized real FF++ temporal splice with synthetic SBV
            already_spliced = float(batch["has_local_bounds"][i1].item()) > 0.5
            if (not already_spliced) and batch["labels"][i0, 0].item() == 0 and rng.random() < self.sbv_prob:
                valid_v = batch["valid"][i0]
                dur_v = float(valid_v.sum().item()) / 20.0
                if dur_v >= 0.8:
                    is_local = (rng.random() < 0.75) and (dur_v > 0.9)
                    if is_local:
                        hi_span = min(2.20, max(0.35, dur_v * 0.70))
                        span = math.exp(rng.uniform(math.log(0.20), math.log(hi_span)))
                        t0 = rng.uniform(0.0, max(0.0, dur_v - span))
                        t1 = min(dur_v, t0 + span)
                    else:
                        t0, t1 = 0.0, dur_v

                    r_fam = rng.random()
                    if r_fam < 0.35:
                        family = "diff_match"
                    elif r_fam < 0.55:
                        family = "diff"
                    elif r_fam < 0.80:
                        family = "sbi_warp"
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
                    batch["is_full_fake"][i0] = 0.0
                    batch["is_full_fake"][i1] = 0.0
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
                            batch["is_full_fake"][i1] = 0.0
                        else:
                            batch["is_full_fake"][i1] = 1.0
                        batch["patch_mask"][i1] = pm

            # Symmetric real-world perturbations (50% full-clip, 50% segment-level!)
            if rng.random() < self.perturb_prob:
                ops = self._sample_perturb_ops(rng)
                if rng.random() < self.segment_perturb_frac:
                    p_span = rng.uniform(0.4, 2.2)
                    pt0 = rng.uniform(0.0, max(0.0, 4.0 - p_span))
                    pt1 = min(4.0, pt0 + p_span)
                    c_sel = torch.nonzero((ctx_times >= pt0) & (ctx_times < pt1), as_tuple=False).flatten()
                    f_sel = torch.nonzero((times >= pt0) & (times < pt1), as_tuple=False).flatten()
                else:
                    c_sel = torch.arange(16, device=self.device)
                    f_sel = torch.arange(80, device=self.device)
                pseed = rng.getrandbits(31)
                self._apply_perturbation_to_tensor(batch["context"][i0:i1 + 1], c_sel, ops, pseed, is_context=True)
                self._apply_perturbation_to_tensor(batch["mouth"][i0:i1 + 1], f_sel, ops, pseed, is_context=False)
                self._apply_perturbation_to_tensor(batch["upper_face"][i0:i1 + 1], f_sel, ops, pseed, is_context=False)
                self._apply_perturbation_to_tensor(batch["host_ring"][i0:i1 + 1], f_sel, ops, pseed, is_context=False)

            # Benign webcam-denoise hard-negative regularization
            if rng.random() < self.webcam_prob:
                w_ops = [("webcam_denoise", dict(sigma=rng.uniform(0.7, 1.4), thresh=rng.uniform(0.03, 0.09)))]
                c_all = torch.arange(16, device=self.device)
                f_all = torch.arange(80, device=self.device)
                wseed = rng.getrandbits(31)
                self._apply_perturbation_to_tensor(batch["context"][i0:i1 + 1], c_all, w_ops, wseed, is_context=True)
                self._apply_perturbation_to_tensor(batch["mouth"][i0:i1 + 1], f_all, w_ops, wseed, is_context=False)
                self._apply_perturbation_to_tensor(batch["upper_face"][i0:i1 + 1], f_all, w_ops, wseed, is_context=False)
                self._apply_perturbation_to_tensor(batch["host_ring"][i0:i1 + 1], f_all, w_ops, wseed, is_context=False)

        return batch
