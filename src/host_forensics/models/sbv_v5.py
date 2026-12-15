"""On-the-fly GPU Self-Blended Diffusion (SDXL-VAE) & Vocos-SBV synthesizer for HoST v5.2.

Operates strictly on genuine training clips in GPU memory (zero extra disk space, 100% zero-shot
with respect to all test generators). Generates localized [t0, t1] visual diffusion lip/face edits,
localized Vocos mel-smoothed speech splices, and symmetric mild laundering controls.
"""
import math
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F
import torchaudio


def _ensure_sbv_deps():
    """Append fallback site-packages at END of sys.path so .venv's transformers/torch always win."""
    fallback = Path("/tmp/venv_gen2025/lib/python3.11/site-packages")
    if fallback.is_dir() and str(fallback) not in sys.path:
        sys.path.append(str(fallback))


def _load_sdxl_vae(device):
    _ensure_sbv_deps()
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix", local_files_only=True, torch_dtype=torch.bfloat16
    )
    return vae.to(device).requires_grad_(False).eval()


def _load_vocos(device):
    _ensure_sbv_deps()
    from vocos import Vocos
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    return voc.to(device).requires_grad_(False).eval()


class OnTheFlySBV(nn.Module):
    """Frozen GPU SDXL-VAE (+ optional Vocos-24kHz) self-blended localized forgery synthesizer."""

    def __init__(self, device="cuda", sbv_prob=0.30, launder_prob=0.15, visual_only=False):
        super().__init__()
        self.device = torch.device(device)
        self.sbv_prob = sbv_prob
        self.launder_prob = launder_prob
        self.visual_only = visual_only
        self.vae = _load_sdxl_vae(self.device)
        if visual_only:
            self.vocos = None
            self.resamp_up = None
            self.resamp_dn = None
        else:
            self.vocos = _load_vocos(self.device)
            self.resamp_up = torchaudio.transforms.Resample(16000, 24000).to(self.device)
            self.resamp_dn = torchaudio.transforms.Resample(24000, 16000).to(self.device)

    @torch.no_grad()
    def _vae_reconstruct(self, rgb_01, sigma_z, res=256):
        """rgb_01: (T, 3, H, W) float in [0, 1] -> reconstructed (T, 3, H, W) in [0, 1]."""
        t_len, _, h, w = rgb_01.shape
        x = F.interpolate(rgb_01, size=(res, res), mode="bilinear", align_corners=False)
        x = (x * 2.0 - 1.0).to(torch.bfloat16)
        chunks = []
        shared_eps = None
        for s in range(0, t_len, 8):
            z = self.vae.encode(x[s:s + 8]).latent_dist.mean
            if shared_eps is None:
                shared_eps = torch.randn((1, *z.shape[1:]), device=z.device, dtype=z.dtype)
            frame_eps = torch.randn_like(z)
            z_pert = z + sigma_z * (0.65 * shared_eps + 0.35 * frame_eps)
            dec = self.vae.decode(z_pert).sample
            chunks.append(((dec.float() + 1.0) * 0.5).clamp(0.0, 1.0))
        rec = torch.cat(chunks, dim=0)
        if rec.shape[-2:] != (h, w):
            rec = F.interpolate(rec, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        return rec

    @torch.no_grad()
    def _mouth_warp(self, clip_01, rng):
        """Subtle oscillating lip/jaw warp simulating neural lip-sync articulation."""
        t, _, h, w = clip_01.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=clip_01.device),
            torch.linspace(-1.0, 1.0, w, device=clip_01.device),
            indexing="ij",
        )
        phase = torch.linspace(0.0, 2.0 * math.pi * rng.uniform(1.0, 2.5), t, device=clip_01.device)
        amp = rng.uniform(0.02, 0.055)
        env = torch.exp(-1.5 * (xx.square() + yy.square())).unsqueeze(0)
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(t, -1, -1, -1).clone()
        grid[..., 0] = (grid[..., 0] + 0.4 * amp * torch.cos(phase).view(t, 1, 1) * env * xx).clamp(-1, 1)
        grid[..., 1] = (grid[..., 1] + amp * torch.sin(phase).view(t, 1, 1) * env * yy).clamp(-1, 1)
        return F.grid_sample(clip_01, grid, mode="bilinear", padding_mode="border", align_corners=False)

    @torch.no_grad()
    def _diff_sbv_visual(self, ctx_u8, mouth_u8, track, valid, t0, t1, rng):
        """Apply localized SDXL-VAE diffusion blend on face/mouth inside [t0, t1]."""
        # ctx_u8: (16, 256, 256, 3), mouth_u8: (80, 112, 112, 3), track: (16, 6)
        ctx_out = ctx_u8.clone()
        mouth_out = mouth_u8.clone()
        sigma_z = rng.uniform(0.05, 0.14)
        mouth_only = rng.random() < 0.65  # Emphasize localized lip-sync (65%) + face diffusion (35%)

        # 1. Context frames overlapping [t0, t1]
        ctx_times = torch.linspace(0.025, 3.975, 16, device=self.device)
        ctx_sel = torch.nonzero((ctx_times >= t0) & (ctx_times < t1), as_tuple=False).flatten()
        if ctx_sel.numel() > 0:
            sub = ctx_u8[ctx_sel].permute(0, 3, 1, 2).float() / 255.0
            rec = self._vae_reconstruct(sub, sigma_z=sigma_z, res=256)
            if sub.shape[0] > 2 and rng.random() < 0.5:
                rec = 0.80 * rec + 0.20 * torch.roll(rec, shifts=1, dims=0)
            yy, xx = torch.meshgrid(
                torch.arange(256, device=self.device, dtype=torch.float32),
                torch.arange(256, device=self.device, dtype=torch.float32),
                indexing="ij",
            )
            tr = track[ctx_sel]  # (K, 6): cx, cy, fw, fh, mx, my
            if mouth_only:
                cx = tr[:, 4].view(-1, 1, 1)
                cy = tr[:, 5].view(-1, 1, 1)
                rx = (0.34 * tr[:, 2]).clamp(min=14.0).view(-1, 1, 1)
                ry = (0.28 * tr[:, 3]).clamp(min=12.0).view(-1, 1, 1)
            else:
                cx = tr[:, 0].view(-1, 1, 1)
                cy = tr[:, 1].view(-1, 1, 1)
                rx = (0.50 * tr[:, 2]).clamp(min=20.0).view(-1, 1, 1)
                ry = (0.52 * tr[:, 3]).clamp(min=22.0).view(-1, 1, 1)
            dist = ((xx.unsqueeze(0) - cx) / rx).square() + ((yy.unsqueeze(0) - cy) / ry).square()
            alpha = ((1.15 - dist) / 0.35).clamp(0.0, 1.0).unsqueeze(1)
            blended = ((1.0 - alpha) * sub + alpha * rec).clamp(0.0, 1.0)
            ctx_out[ctx_sel] = (blended.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)

        # 2. Fast 20 Hz mouth crops overlapping [t0, t1]
        m_times = (torch.arange(80, device=self.device, dtype=torch.float32) + 0.5) / 20.0
        m_sel = torch.nonzero((m_times >= t0) & (m_times < t1) & valid, as_tuple=False).flatten()
        if m_sel.numel() > 0:
            # Subsample VAE calls by 2x along time for speed and interpolate back cleanly
            sub_m = mouth_u8[m_sel].permute(0, 3, 1, 2).float() / 255.0
            if rng.random() < 0.65:
                sub_w = self._mouth_warp(sub_m, rng)
            else:
                sub_w = sub_m
            step_t = 2 if sub_w.shape[0] > 8 else 1
            rec_sub = self._vae_reconstruct(sub_w[::step_t], sigma_z=sigma_z, res=128)
            if step_t == 2:
                rec_m = F.interpolate(
                    rec_sub.permute(1, 2, 3, 0).reshape(-1, 1, rec_sub.shape[0]),
                    size=sub_w.shape[0], mode="linear", align_corners=False,
                ).view(3, 112, 112, sub_w.shape[0]).permute(3, 0, 1, 2)
            else:
                rec_m = rec_sub
            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, 112, device=self.device),
                torch.linspace(-1.0, 1.0, 112, device=self.device),
                indexing="ij",
            )
            dist = (xx / 0.72).square() + (yy / 0.62).square()
            alpha = ((1.15 - dist) / 0.35).clamp(0.0, 1.0).view(1, 1, 112, 112)
            blended_m = ((1.0 - alpha) * sub_m + alpha * rec_m).clamp(0.0, 1.0)
            mouth_out[m_sel] = (blended_m.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8)

        return ctx_out, mouth_out

    @torch.no_grad()
    def _vocos_sbv_audio(self, wav_16k, amask, t0, t1, rng):
        """Apply localized Vocos 24kHz mel-smoothed + perturbed splice inside [t0, t1]."""
        s0 = max(0, min(64000 - 1600, int(round(t0 * 16000))))
        s1 = max(s0 + 1600, min(64000, int(round(t1 * 16000))))
        if not amask[s0:s1].any():
            return wav_16k, False
        seg = wav_16k[s0:s1].float().unsqueeze(0)
        seg_24k = self.resamp_up(seg)
        feats = self.vocos.feature_extractor(seg_24k)
        if rng.random() < 0.75:
            feats_sm = F.avg_pool1d(feats, kernel_size=3, stride=1, padding=1)
            alpha = rng.uniform(0.18, 0.50)
            feats = (1.0 - alpha) * feats + alpha * feats_sm
        noise_std = rng.uniform(0.03, 0.14)
        feats = feats + torch.randn_like(feats) * noise_std
        rec_24k = self.vocos.decode(feats)
        rec_16k = self.resamp_dn(rec_24k).squeeze(0)

        seg_len = s1 - s0
        if rec_16k.numel() < seg_len:
            rec_16k = F.pad(rec_16k, (0, seg_len - rec_16k.numel()))
        else:
            rec_16k = rec_16k[:seg_len]

        orig_seg = wav_16k[s0:s1].float()
        orig_rms = orig_seg.square().mean().sqrt().clamp_min(1e-4)
        rec_rms = rec_16k.square().mean().sqrt().clamp_min(1e-4)
        rec_16k = (rec_16k * (orig_rms / rec_rms)).clamp(-0.98, 0.98)

        out = wav_16k.float().clone()
        fade_n = min(480, seg_len // 4)  # 30 ms cosine crossfade
        if fade_n > 8:
            t = torch.linspace(0.0, math.pi, fade_n, device=self.device)
            fi = 0.5 * (1.0 - torch.cos(t))
            fo = 1.0 - fi
            rec_16k[:fade_n] = fo * orig_seg[:fade_n] + fi * rec_16k[:fade_n]
            rec_16k[-fade_n:] = fi * orig_seg[-fade_n:] + fo * rec_16k[-fade_n:]
        out[s0:s1] = rec_16k
        return (out * amask.float()).to(wav_16k.dtype), True

    @torch.no_grad()
    def _symmetric_launder(self, ctx_pair, mouth_pair):
        """Apply identical mild spatial smoothing/re-encoding proxy to BOTH views of a pair."""
        for tensor in (ctx_pair, mouth_pair):
            # tensor: (2, T, H, W, 3) uint8
            b, t, h, w, c = tensor.shape
            x = tensor.reshape(b * t, h, w, c).permute(0, 3, 1, 2).float() / 255.0
            small = F.interpolate(x, size=(max(32, h // 2), max(32, w // 2)), mode="area")
            up = F.interpolate(small, size=(h, w), mode="bicubic", align_corners=False)
            hf = x - F.avg_pool2d(x, 3, 1, 1)
            out = (up + 0.30 * torch.tanh(hf * 3.0)).clamp(0.0, 1.0)
            tensor.copy_((out.permute(0, 2, 3, 1).reshape(b, t, h, w, c) * 255.0).round().to(torch.uint8))

    @torch.no_grad()
    def apply_batch(self, batch, step_seed):
        """Augment a GPU training batch in-place with on-the-fly Diff-SBV, Vocos-SBV, and laundering."""
        rng = random.Random(step_seed)
        n_pairs = batch["labels"].shape[0] // 2
        times = (torch.arange(80, device=self.device, dtype=torch.float32) + 0.5) / 20.0

        for pi in range(n_pairs):
            i0, i1 = 2 * pi, 2 * pi + 1
            # Only synthesize SBV from verified clean visual hosts (labels[i0, 0] == 0)
            if batch["labels"][i0, 0].item() == 0 and rng.random() < self.sbv_prob:
                valid_v = batch["valid"][i0]
                dur_v = float(valid_v.sum().item()) / 20.0
                if dur_v < 1.0:
                    continue
                # 65% localized [0.4s..2.0s] splice (matches LatentSync/F5-TTS stress!), 35% full-clip
                if rng.random() < 0.65 and dur_v > 1.2:
                    span = rng.uniform(0.45, min(2.0, dur_v * 0.65))
                    t0 = rng.uniform(0.0, max(0.0, dur_v - span))
                    t1 = min(dur_v, t0 + span)
                else:
                    t0, t1 = 0.0, dur_v

                if self.visual_only or self.vocos is None:
                    has_aud = False
                    do_vis = True
                    do_aud = False
                else:
                    has_aud = bool(batch["amask"][i0].any().item()) and batch["labels"][i0, 1].item() == 0
                    r_mode = rng.random()
                    do_vis = (r_mode < 0.70) or (not has_aud)
                    do_aud = has_aud and (r_mode >= 0.45)

                # Start view i1 as an exact copy of clean host i0
                for k in ("context", "track", "mouth", "visible", "valid", "audio", "amask"):
                    batch[k][i1].copy_(batch[k][i0])
                batch["labels"][i1, 0] = 0.0
                batch["labels"][i1, 1] = 0.0 if has_aud else -1.0
                batch["event"][i0, 0] = 0.0
                batch["event"][i1, 0] = 0.0
                batch["bounds"][i0, 0].zero_()
                batch["bounds"][i1, 0].zero_()
                if has_aud:
                    batch["event"][i0, 1] = 0.0
                    batch["event"][i1, 1] = 0.0
                    batch["bounds"][i0, 1].zero_()
                    batch["bounds"][i1, 1].zero_()
                else:
                    batch["event"][i1, 1] = -1.0

                mask_t = (times >= t0) & (times < t1)
                if do_vis and mask_t.any():
                    c_new, m_new = self._diff_sbv_visual(
                        batch["context"][i0], batch["mouth"][i0], batch["track"][i0],
                        batch["valid"][i0], t0, t1, rng,
                    )
                    batch["context"][i1] = c_new
                    batch["mouth"][i1] = m_new
                    batch["labels"][i1, 0] = 1.0
                    batch["event"][i1, 0, mask_t] = 1.0
                    batch["bounds"][i1, 0, mask_t, 0] = times[mask_t] - t0
                    batch["bounds"][i1, 0, mask_t, 1] = t1 - times[mask_t]

                if do_aud and mask_t.any():
                    a_new, ok = self._vocos_sbv_audio(
                        batch["audio"][i0], batch["amask"][i0], t0, t1, rng
                    )
                    if ok:
                        batch["audio"][i1] = a_new
                        batch["labels"][i1, 1] = 1.0
                        batch["event"][i1, 1, mask_t] = 1.0
                        batch["bounds"][i1, 1, mask_t, 0] = times[mask_t] - t0
                        batch["bounds"][i1, 1, mask_t, 1] = t1 - times[mask_t]

            # Symmetric mild laundering applied identically to both views (prevents OOD codec/enhancer FAR)
            if rng.random() < self.launder_prob:
                self._symmetric_launder(batch["context"][i0:i1 + 1], batch["mouth"][i0:i1 + 1])
        return batch
