"""Evaluate OmniHost v7o checkpoint on the 51 strictly unseen ANAKIN holdout URLs (non-face general edits)."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from host_forensics.benchmark.adapters import load_model
from host_forensics.data import v7o as data


def _auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos, neg = y_true == 1, y_true == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    for vi in np.flatnonzero(counts > 1):
        m = inv == vi
        ranks[m] = ranks[m].mean()
    n_pos, n_neg = pos.sum(), neg.sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--anakin-root", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.monotonic()
    anakin_pairs, _ = data._anakin_groups(args.anakin_root)
    holdout = anakin_pairs["holdout"]
    print(f"ANAKIN 0-shot holdout groups: {len(holdout)}", flush=True)

    adapter = load_model(args.checkpoint, "cuda")
    model = adapter.model
    model.eval()

    y_true, y_score, y_flag = [], [], []
    mask_inter = mask_union = mask_tp = mask_fp = mask_fn = 0.0
    n_masked_clips = 0

    for g in holdout:
        for view in g.views:
            pred = adapter.predict(view.file)
            y_true.append(int(view.visual))
            y_score.append(float(pred["tracks"]["visual"]["standardized_score"]))
            y_flag.append(bool(pred["flagged"]))

            # Measure spatial mask IoU/F1 on the first 4 s window of edited videos with exact PNG masks
            if view.visual == 1 and view.mask_zip:
                ev = data.sample_eval_view(view, 0.0, native_if_hd=False)
                pm_gt = ev["patch_mask"]
                valid_vol = ev["valid_t"][:, None, None] & ev["valid_sp"][None, :, :]
                pos_gt = (pm_gt > 0.5) & valid_vol
                if pos_gt.any():
                    n_masked_clips += 1
                    batch = {k: torch.as_tensor(v).unsqueeze(0).cuda() for k, v in ev.items()}
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(batch)
                    pred_m = (out["mask_logits"][0].float().cpu().numpy() > 0.0) & valid_vol
                    tp = float((pred_m & pos_gt).sum())
                    fp = float((pred_m & (~pos_gt) & valid_vol).sum())
                    fn = float(((~pred_m) & pos_gt).sum())
                    mask_tp += tp
                    mask_fp += fp
                    mask_fn += fn
                    mask_inter += tp
                    mask_union += float((pred_m | pos_gt).sum())

    y_true_a = np.array(y_true)
    y_flag_a = np.array(y_flag)
    auroc = _auroc(y_true, y_score)
    recall = float(y_flag_a[y_true_a == 1].mean()) if (y_true_a == 1).any() else 0.0
    far = float(y_flag_a[y_true_a == 0].mean()) if (y_true_a == 0).any() else 0.0
    sp_iou = float(mask_inter / mask_union) if mask_union > 0 else 0.0
    sp_f1 = float(2.0 * mask_tp / (2.0 * mask_tp + mask_fp + mask_fn)) if (2.0 * mask_tp + mask_fp + mask_fn) > 0 else 0.0

    report = dict(
        checkpoint=args.checkpoint,
        n_groups=len(holdout),
        n_real=int((y_true_a == 0).sum()),
        n_fake=int((y_true_a == 1).sum()),
        auroc=round(auroc, 4),
        recall_at_native_cutoff=round(recall, 4),
        far_at_native_cutoff=round(far, 4),
        n_masked_clips=n_masked_clips,
        spatial_patch_iou=round(sp_iou, 4),
        spatial_patch_f1=round(sp_f1, 4),
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print("ANAKIN 0-SHOT HOLDOUT RESULT:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
