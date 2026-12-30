#!/usr/bin/env python3
"""Scan a captured full b0 Y frame over ROI grid with C0/C1, decode via device formula.

This is a PC-only diagnostic on a real b0 frame captured by aed_sync9. It does
not replace the device ring; it shows whether the captured bird scene contains
any ROI where C1 would exceed Tlow and whether its predicted eye points land
near the manually located eye.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\Agent")
C1 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
sys.path.insert(0, str(C1 / "scripts"))
import stage74_torch as st  # noqa: E402
from r3_camera_eval import load_model_from_spec, summarize_scores  # noqa: E402


def make_crop(Y: np.ndarray, cx: int, cy: int, side: int) -> np.ndarray:
    h, w = Y.shape
    x0 = cx - side // 2
    y0 = cy - side // 2
    gx = np.clip(np.arange(x0, x0 + side), 0, w - 1)
    gy = np.clip(np.arange(y0, y0 + side), 0, h - 1)
    return np.ascontiguousarray(Y[np.ix_(gy, gx)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-dir", type=Path, required=True)
    ap.add_argument("--eye-x", type=float, required=True)
    ap.add_argument("--eye-y", type=float, required=True)
    ap.add_argument("--step", type=int, default=16)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    Y = np.load(args.capture_dir / "b0_Y.npy")
    H, W = Y.shape
    eye = np.array([args.eye_x, args.eye_y], dtype=np.float64)
    records = []
    xs = []
    for cx in range(args.step // 2, W, args.step):
        for cy in range(args.step // 2, H, args.step):
            for side in range(64, 121, 8):
                crop = make_crop(Y, cx, cy, side)
                x64 = st.warp_roi_corner_u8_torch(torch.from_numpy(crop), out_h=64, out_w=64, gain=128)
                xs.append(x64.numpy())
                records.append({"cx": cx, "cy": cy, "side": side, "x0": cx - side // 2, "y0": cy - side // 2})
    X = np.stack(xs, 0)  # warp_roi_corner already returns [1,64,64] -> [N,1,64,64]
    print("scan candidates", X.shape, "frame", Y.shape, "eye", eye.tolist())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = {
        "C0_r4b_ep02": "ckpt:" + str(C1 / "baseline_r4b_calib" / "params_ep02.pt"),
        "C1_full_ep12": str(C1 / "work" / "bird_eye_stage74_c1_full_ep12_weights"),
    }
    report = {"capture_dir": str(args.capture_dir), "frame_shape": [H, W], "eye_px": [args.eye_x, args.eye_y],
              "grid": {"step": args.step, "sizes": [64, 72, 80, 88, 96, 104, 112, 120]}, "models": {}}
    for tag, spec in specs.items():
        model, meta = load_model_from_spec(spec, device)
        model.eval()
        with torch.no_grad():
            outs = []
            for i in range(0, len(X), 256):
                o = model(torch.from_numpy(X[i:i + 256]).to(device))
                outs.append({k: o[k].detach().cpu().numpy() for k in ("p_raw", "p3_raw", "score_hard")})
        p_raw = np.concatenate([o["p_raw"] for o in outs], 0)
        score = np.concatenate([o["score_hard"] for o in outs], 0)
        rows = []
        for i, r in enumerate(records):
            side = r["side"]
            # Device formula: top_left + raw/16384 * side. Works for C0 as "what device would output".
            p1 = np.array([r["x0"] + p_raw[i, 0] / 16384.0 * side, r["y0"] + p_raw[i, 1] / 16384.0 * side])
            p2 = np.array([r["x0"] + p_raw[i, 2] / 16384.0 * side, r["y0"] + p_raw[i, 3] / 16384.0 * side])
            d1 = float(np.linalg.norm(p1 - eye)); d2 = float(np.linalg.norm(p2 - eye))
            rows.append({**r, "score": float(score[i]), "p1x": float(p1[0]), "p1y": float(p1[1]),
                         "p2x": float(p2[0]), "p2y": float(p2[1]),
                         "eye_dist_px": min(d1, d2), "best_eye": "P1" if d1 <= d2 else "P2"})
        rows_sorted = sorted(rows, key=lambda x: x["score"], reverse=True)
        near = [x for x in rows if x["eye_dist_px"] <= 8.0]
        max_near = max(near, key=lambda x: x["score"]) if near else None
        max_row = rows_sorted[0]
        ge = [x for x in rows if x["score"] >= 0.4928]
        by_side = {}
        for side in sorted({r["side"] for r in rows}):
            rs = [r for r in rows if r["side"] == side]
            ns = [r for r in rs if r["eye_dist_px"] <= 8.0]
            by_side[str(side)] = {
                "max_score": max(r["score"] for r in rs),
                "n_ge_tlow": sum(1 for r in rs if r["score"] >= 0.4928),
                "near_eye_max_score": max((r["score"] for r in ns), default=None),
                "near_eye_n_ge_tlow": sum(1 for r in ns if r["score"] >= 0.4928),
            }
        block = {
            "model": meta,
            "score": summarize_scores(score, 0.4928, 0.8),
            "n_candidates": len(rows),
            "global_max": {"score": max_row["score"], **{k: max_row[k] for k in ("cx", "cy", "side", "eye_dist_px")},
                           "p1": [max_row["p1x"], max_row["p1y"]], "p2": [max_row["p2x"], max_row["p2y"]]},
            "n_ge_tlow": len(ge),
            "by_side": by_side,
            "ge_tlow_top5": sorted(ge, key=lambda x: x["score"], reverse=True)[:5],
            "eye_within_8px": {
                "n": len(near),
                "max_score": max_near["score"] if max_near else None,
                "max_window": None if max_near is None else {k: max_near[k] for k in ("cx", "cy", "side", "eye_dist_px", "score")},
                "n_ge_tlow": sum(1 for x in near if x["score"] >= 0.4928),
            },
            "top20": rows_sorted[:20],
        }
        report["models"][tag] = block
        print(tag, json.dumps({k: block[k] for k in ("global_max", "n_ge_tlow", "eye_within_8px")}, ensure_ascii=False))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
