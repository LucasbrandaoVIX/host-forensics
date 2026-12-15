"""On-the-fly GPU 3-family visual Self-Blended Video (Multi-SBV) synthesizer for HoST v6.

Operates strictly on genuine training clips in GPU memory (zero extra disk space, 100% zero-shot
with respect to all test generators). Synthesizes three complementary manipulation mechanisms
with exact temporal [t0, t1] intervals AND exact 16x16 patch masks:
  1. Multi-VAE Diffusion SBV (SD-1.5 VAE + SDXL VAE) — targets diffusion lip-sync & diffusion swaps
  2. Classical Warp + Color/Blur Blend SBV — targets GAN/AE face swaps & blending boundaries
  3. Kinematic Expression-Warp SBV — targets neural facial reenactment & SyncNet-hardened lip-sync
Plus symmetric mild laundering applied identically to paired views (including host_ring).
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


class MultiFamilyVisualSBV(nn.Module):
    """Frozen GPU Multi-VAE Diffusion + Warp-Blend + Kinematic visual SBV engine."""

    def __init__(self, device="cuda", sbv_prob=0.35, launder_prob=0.20, load_vaes=True):
        super().__init__()
        self.device = torch.device(device)
        self.sbv_prob = float(sbv_prob)
        self.launder_prob = float(launder_prob)
        self.vaes = {}
        if load_vaes:
            for name, repo in (
                ("sdxl", "madebyollin/sdxl-vae-fp16-fix"),
                ("sd15", "stabilityai/sd-vae-ft-mse"),
            ):
                try:
                    self.vaes[name] = _load_vae(repo, self.device)
                except Exception as exc:
                    print(f"[MultiSBV] Warning: could not load {repo}: {exc}", flush=True)
            if not self.vaes:
                raise RuntimeError("No local VAE found for MultiFamilyVisualSBV")

    @torch.no_grad()
    def _vae_reconstruct(self, vae, rgb_01, sigma_z, res=256):
        t_len, _, h, w = rgb_01.shape
        x = F.interpolate(rgb_01, size=(res, res), mode="bilinear", align_corners=False)
        x = (x * 2.0 - 1.0).to(torch.bfloat16)
        chunks = []
        shared_eps = None
        for s in range(0, t_len, 8):
            z = vae.encode(x[s:s + 8]).latent_dist.mean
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
    def _region_alpha(self, track_sub, mouth_only, rng):
        """Return soft feathered mask (K, 1, 256, 256) in [0, 1] over face or mouth/lower-face."""
        yy, xx = torch.meshgrid(
            torch.arange(256, device=self.device, dtype=torch.float32),
            torch.arange(256, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        if mouth_only:
            cx = track_sub[:, 4].view(-1, 1, 1)
            cy = track_sub[:, 5].view(-1, 1, 1)
            rx = (rng.uniform(0.28, 0.42) * track_sub[:, 2]).clamp(min=14.0).view(-1, 1, 1)
            ry = (rng.uniform(0.24, 0.36) * track_sub[:, 3]).clamp(min=12.0).view(-1, 1, 1)
        else:
            cx = track_sub[:, 0].view(-1, 1, 1)
            cy = track_sub[:, 1].view(-1, 1, 1)
            rx = (rng.uniform(0.42, 0.56) * track_sub[:, 2]).clamp(min=20.0).view(-1, 1, 1)
            ry = (rng.uniform(0.46, 0.58) * track_sub[:, 3]).clamp(min=22.0).view(-1, 1, 1)
        dist = ((xx.unsqueeze(0) - cx) / rx).square() + ((yy.unsqueeze(0) - cy) / ry).square()
        feather = rng.uniform(0.22, 0.45)
        alpha = ((1.0 + 0.5 * feather - dist) / feather).clamp(0.0, 1.0).unsqueeze(1)
        return alpha

    @torch.no_grad()
    def _mouth_alpha(self, rng):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 112, device=self.device),
            torch.linspace(-1.0, 1.0, 112, device=self.device),
            indexing="ij",
        )
        rx = rng.uniform(0.60, 0.80)
        ry = rng.uniform(0.52, 0.72)
        dist = (xx / rx).square() + (yy / ry).square()
        return ((1.15 - dist) / 0.35).clamp(0.0, 1.0).view(1, 1, 112, 112)

    @torch.no_grad()
    def _affine_color_warp(self, clip_01, rng):
        """Classical SBI-style spatial warp + color/blur mismatch (GAN/AE face-swap proxy)."""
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

        # Mild inner-face resolution/sharpness mismatch (characteristic of cropped swap decoders)
        if rng.random() < 0.75:
            scale = rng.uniform(0.45, 0.80)
            sh, sw = max(24, int(round(h * scale))), max(24, int(round(w * scale)))
            warped = F.interpolate(
                F.interpolate(warped, size=(sh, sw), mode="area"),
                size=(h, w), mode="bilinear", align_corners=False,
            )
        # Subtle RGB channel gain/offset mismatch
        gain = torch.tensor([rng.uniform(0.93, 1.07) for _ in range(3)], device=clip_01.device).view(1, 3, 1, 1)
        bias = torch.tensor([rng.uniform(-0.03, 0.03) for _ in range(3)], device=clip_01.device).view(1, 3, 1, 1)
        warped = (warped * gain + bias).clamp(0.0, 1.0)
        return warped

    @torch.no_grad()
    def _kinematic_warp(self, clip_01, rng):
        """Non-rigid oscillating lip/jaw/cheek deformation simulating neural reenactment/lip-sync."""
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
        if t > 2 and rng.random() < 0.5:
            out = 0.85 * out + 0.15 * torch.roll(out, shifts=1, dims=0)
        return out.clamp(0.0, 1.0)

    @torch.no_grad()
    def _synthesize_visual(self, ctx_u8, mouth_u8, track, valid, t0, t1, family, rng):
        ctx_out = ctx_u8.clone()
        mouth_out = mouth_u8.clone()
        patch_mask = torch.zeros((16, 16, 16), device=self.device, dtype=torch.float32)

        mouth_only = (family == "diff" and rng.random() < 0.65) or (family == "kinematic" and rng.random() < 0.50)
        vae_name = rng.choice(list(self.vaes.keys())) if self.vaes else None
        vae = self.vaes[vae_name] if vae_name else None
        sigma_z = rng.uniform(0.05, 0.15)

        # 1. Context frames overlapping [t0, t1]
        ctx_times = torch.linspace(0.025, 3.975, 16, device=self.device)
        ctx_sel = torch.nonzero((ctx_times >= t0) & (ctx_times < t1), as_tuple=False).flatten()
        if ctx_sel.numel() > 0:
            sub = ctx_u8[ctx_sel].permute(0, 3, 1, 2).float() / 255.0
            if family == "diff" and vae is not None:
                rec = self._vae_reconstruct(vae, sub, sigma_z=sigma_z, res=256)
                if sub.shape[0] > 2 and rng.random() < 0.5:
                    rec = 0.82 * rec + 0.18 * torch.roll(rec, shifts=1, dims=0)
            elif family == "warp":
                rec = self._affine_color_warp(sub, rng)
            else:
                rec = self._kinematic_warp(sub, rng)
                if vae is not None and rng.random() < 0.35:
                    rec = self._vae_reconstruct(vae, rec, sigma_z=sigma_z * 0.6, res=256)

            alpha = self._region_alpha(track[ctx_sel], mouth_only=mouth_only, rng=rng)
            blended = ((1.0 - alpha) * sub + alpha * rec).clamp(0.0, 1.0)
            ctx_out[ctx_sel] = (blended.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)
            # Downsample exact spatial blend mask to 16x16 patch grid for spatial supervision
            pm = F.avg_pool2d(alpha, kernel_size=16, stride=16).squeeze(1)
            patch_mask[ctx_sel] = (pm > 0.15).float()

        # 2. Native-resolution 20 Hz mouth crops overlapping [t0, t1]
        m_times = (torch.arange(80, device=self.device, dtype=torch.float32) + 0.5) / 20.0
        m_sel = torch.nonzero((m_times >= t0) & (m_times < t1) & valid, as_tuple=False).flatten()
        if m_sel.numel() > 0:
            sub_m = mouth_u8[m_sel].permute(0, 3, 1, 2).float() / 255.0
            if family == "diff" and vae is not None:
                sub_w = self._kinematic_warp(sub_m, rng) if rng.random() < 0.60 else sub_m
                step_t = 2 if sub_w.shape[0] > 8 else 1
                rec_sub = self._vae_reconstruct(vae, sub_w[::step_t], sigma_z=sigma_z, res=128)
                if step_t == 2:
                    rec_m = F.interpolate(
                        rec_sub.permute(1, 2, 3, 0).reshape(-1, 1, rec_sub.shape[0]),
                        size=sub_w.shape[0], mode="linear", align_corners=False,
                    ).view(3, 112, 112, sub_w.shape[0]).permute(3, 0, 1, 2)
                else:
                    rec_m = rec_sub
            elif family == "warp":
                rec_m = self._affine_color_warp(sub_m, rng)
            else:
                rec_m = self._kinematic_warp(sub_m, rng)

            alpha_m = self._mouth_alpha(rng)
            blended_m = ((1.0 - alpha_m) * sub_m + alpha_m * rec_m).clamp(0.0, 1.0)
            mouth_out[m_sel] = (blended_m.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)

        return ctx_out, mouth_out, patch_mask

    @torch.no_grad()
    def _symmetric_launder(self, tensors):
        """Apply identical mild spatial smoothing/restoration proxy to BOTH views (and host_ring)."""
        for tensor in tensors:
            b, t, h, w, c = tensor.shape
            x = tensor.reshape(b * t, h, w, c).permute(0, 3, 1, 2).float() / 255.0
            small = F.interpolate(x, size=(max(24, h // 2), max(24, w // 2)), mode="area")
            up = F.interpolate(small, size=(h, w), mode="bicubic", align_corners=False)
            hf = x - F.avg_pool2d(x, 3, 1, 1)
            out = (up + 0.30 * torch.tanh(hf * 3.0)).clamp(0.0, 1.0)
            tensor.copy_((out.permute(0, 2, 3, 1).reshape(b, t, h, w, c) * 255.0).round().to(torch.uint8))

    @torch.no_grad()
    def apply_batch(self, batch, step_seed):
        rng = random.Random(step_seed)
        n_pairs = batch["labels"].shape[0] // 2
        times = (torch.arange(80, device=self.device, dtype=torch.float32) + 0.5) / 20.0

        for pi in range(n_pairs):
            i0, i1 = 2 * pi, 2 * pi + 1
            if batch["labels"][i0, 0].item() == 0 and rng.random() < self.sbv_prob:
                valid_v = batch["valid"][i0]
                dur_v = float(valid_v.sum().item()) / 20.0
                if dur_v < 1.0:
                    continue
                # 65% localized [0.35s..2.2s] edits, 35% full-clip edits
                if rng.random() < 0.65 and dur_v > 1.1:
                    span = rng.uniform(0.35, min(2.2, dur_v * 0.65))
                    t0 = rng.uniform(0.0, max(0.0, dur_v - span))
                    t1 = min(dur_v, t0 + span)
                else:
                    t0, t1 = 0.0, dur_v

                r_fam = rng.random()
                family = "diff" if r_fam < 0.40 else ("warp" if r_fam < 0.75 else "kinematic")

                for k in ("context", "track", "mouth", "host_ring", "visible", "valid"):
                    batch[k][i1].copy_(batch[k][i0])
                batch["corpus_id"][i1] = batch["corpus_id"][i0]
                batch["labels"][i1, 0] = 0.0
                batch["labels"][i1, 1] = -1.0
                batch["event"][i0, 0] = 0.0
                batch["event"][i1, 0] = 0.0
                batch["bounds"][i0, 0].zero_()
                batch["bounds"][i1, 0].zero_()
                batch["patch_mask"][i0].zero_()
                batch["patch_mask"][i1].zero_()

                mask_t = (times >= t0) & (times < t1)
                if mask_t.any():
                    c_new, m_new, pm = self._synthesize_visual(
                        batch["context"][i0], batch["mouth"][i0], batch["track"][i0],
                        batch["valid"][i0], t0, t1, family, rng,
                    )
                    batch["context"][i1] = c_new
                    batch["mouth"][i1] = m_new
                    batch["labels"][i1, 0] = 1.0
                    batch["event"][i1, 0, mask_t] = 1.0
                    batch["bounds"][i1, 0, mask_t, 0] = times[mask_t] - t0
                    batch["bounds"][i1, 0, mask_t, 1] = t1 - times[mask_t]
                    batch["patch_mask"][i1] = pm

            if rng.random() < self.launder_prob:
                self._symmetric_launder((
                    batch["context"][i0:i1 + 1],
                    batch["mouth"][i0:i1 + 1],
                    batch["host_ring"][i0:i1 + 1],
                ))
        return batch
