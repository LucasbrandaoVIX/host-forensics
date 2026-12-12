# HostForensics — Snapshot Congelado `v3.0-baseline` (Pré-`v4`)

- **Git Tag:** `v3.0-baseline` (baseado em `a319bcc`)
- **Objetivo deste arquivo:** Documentar e congelar os resultados completos da família `HoST-MoE` (`v2 DINOv3`, `v3 CLIP Diff-SBV`, `AV v2`, `XL SigLIP-384` e `AV-XL 336px`) — incluindo a **auditoria direta sob o protocolo SOTA (`1.3×` / `32 frames` / `Dual-Crop` em HQ limpo)** nos `1.553` vídeos originais — antes do início da campanha de treino `HoST-MoE v4`.
- **Arquivos brutos de evidência (JSON):**
  - `paper/figures/v3_diff_sbv_results.json`
  - `paper/figures/host_xl_results.json`
  - `paper/figures/sota_protocol_13x_32f_results.json`

---

## 1. Checkpoints Congelados (`v2` / `v3` / `XL`)

| Modelo | Backbone | Checkpoint | Papel no Snapshot |
| :--- | :--- | :--- | :--- |
| **`HoST-MoE v3 CLIP (Diff-SBV)`** | `CLIP-ViT-L/14` (`224²`) | `checkpoints/diff_sbv_v3/host_moe_v3_clip/host_moe_calibrated.pt` | Melhor visual geral zero-shot em cena aberta (`DF40-14` `92,3%`, `THB-6` `81,6%`, `LatentSync` `90,1%`) |
| **`HoST-MoE v2 DINOv3 (Dual-Host)`** | `DINOv3-ViT-L/16` (`256²`) | `checkpoints/ffpp_dinov3/host_moe_v2_dual_norm/host_moe_calibrated.pt` | Melhor visual em swaps + HQ `Dual-Crop 32f` (`Celeb-DF` `93,9%`, `DFD` `95,7%`, `DF40 Swaps` `97,4%`, `FaceShifter` `93,1%`) e máscaras (`48,8%` mIoU) |
| **`HoST-MoE-XL SigLIP-384`** | `SigLIP-SO400M` (`384²`) | `checkpoints/host_xl/host_xl_siglip384/host_moe_calibrated.pt` | Pico em swaps específicos (`HeyGen 100%`, `InSwapper 99,9%`), mas sofreu desbalanceamento por fonte em `THB`/`LatentSync` |
| **`HoST-MoE Track 3 AV v2`** | `CLIP-L/14` + `WavLM-Large` | `checkpoints/diff_sbv_v3/host_av_v2_diff_vocos/host_moe_calibrated.pt` | Melhor atribuição 4-vias (`94,6%`, `2,5%` bleed) e timestamps zero-shot 2025 (`43,5%` AV-mAP) |
| **`HoST-MoE-XL Track 3 AV`** | `CLIP-L/14-336` + `WavLM-Large` | `checkpoints/host_xl/host_xl_av_clip336/host_moe_calibrated.pt` | Melhor detecção binária AV (`99,98%` LAV-DF / `0,5%` EER, `98,9%` `F5-TTS` zero-shot); motivou o `StopGrad Anti-Bleed` da `v4` |

---

## 2. Descoberta Empírica: Protocolo SOTA HQ (`32 frames` + `1.3×` / `Dual-Crop`) — Sem Retreino

Avaliação direta em `1.553` vídeos originais em HQ (sem recompressão CRF35 artificial, igual ao protocolo de `Effort` / `ForensicsAdapter` / `MoSTE`), executada em `scripts/eval_sota_protocol_13x_32f.py`:

| Modelo & Protocolo | `Celeb-DF-v2` | `Google DFD` | `FaceShifter` | `DF40` 8 Swaps | `DF40` 6 Reenact | `LatentSync-1.6` Full | `LatentSync-1.6` Loc (`~1,1s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3 CLIP` (`2.0× / 8f` HQ)** | `92,49%` | `91,01%` | `89,82%` | `91,23%` | `63,78%` | `78,08%` | `56,80%` |
| **`v3 CLIP` (`2.0× / 32f` HQ)** | `91,68%` | `90,98%` | `91,74%` | `92,72%` | `64,43%` | `84,16%` | `59,68%` |
| **`v3 CLIP` (`1.3× / 32f` HQ)** | `88,78%` | `89,92%` | `77,69%` | `86,35%` | `50,51%` | `86,48%` | `59,28%` |
| **`v3 CLIP` (`Dual-Crop / 32f Max` HQ)** | `90,51%` | `93,67%` | `86,38%` | `91,06%` | `56,61%` | **`87,20%`** | **`64,00%`** |
| **`v2 DINOv3` (`2.0× / 8f` HQ)** | `93,01%` | `94,73%` | `89,44%` | `96,26%` | `79,68%` | `75,36%` | `53,84%` |
| **`v2 DINOv3` (`1.3× / 32f` HQ)** | `93,31%` | `95,56%` | `91,81%` | `97,29%` | `77,89%` | `77,12%` | `60,96%` |
| **`v2 DINOv3` (`Dual-Crop / 32f` HQ)** | **`93,85%`** | **`95,71%`** | **`93,06%`** | **`97,37%`** | **`82,82%`** | `77,44%` | `60,96%` |

### Conclusões-Chave que Direcionam a `v4`
1. **No protocolo HQ limpo com `Dual-Crop + 32f`, `HoST-MoE` já atinge o patamar dos SOTA binários sem retreino:** `93,85%` `Celeb-DF-v2`, `95,71%` `Google DFD` (acima de `ForensicsAdapter` `93,3%`), `93,06%` `FaceShifter` e `97,37%` média nos 8 swaps do `DF40` (`InSwapper 99,5%`, `UniFace 99,6%`, `SimSwap 99,3%`).
2. **Por que `1.3×` isolado derruba `TalkingHeadBench` (`81,6%` em cena inteira → `43–58%` em recorte MTCNN fechado):** Como o próprio paper do `TalkingHeadBench` apontou, `Hallo2`/`EmoPortrait`/`LivePortrait` deixam pistas no **pescoço e transição cabeça-fundo** — recortar só o rosto (`1.3×`) remove o sinal *host*. Por isso a `v4` treina nativamente em **Dual-Crop (`2.0×` host + `1.3×` rosto)** + **`Kinematic-Diff-SBV`** + **`lse_peak`** + **`StopGrad Anti-Bleed KP-Verify`**.
