#!/usr/bin/env python3
"""Evaluate models on held-out A7R3A same-domain bird annotations.

If annotations are missing, writes ANNOTATIONS_MISSING and exits cleanly.
Never self-labels images or mixes them into CUB val.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\Agent")
R3 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
SCRIPTS = R3 / "scripts"
sys.path.insert(0, str(SCRIPTS))
import r3_data as bd  # noqa: E402
import r3_eval as ev  # noqa: E402
from r3_same_domain import load_same_domain_groups  # noqa: E402
from r3_camera_eval import load_model_from_spec, summarize_scores  # noqa: E402


def build_eval_crops(groups: list[dict], cache: dict, seed: int = 20261229):
    xs, meta = [], []
    for gi, g in enumerate(groups):
        rng = np.random.default_rng(seed * 1000003 + gi * 9176 + 11)
        box = tgt = None
        for _ in range(80):
            box = bd.sample_positive_box(g, rng, camera_prob=1.0)
            tgt = bd.targets_from_box(g, box["x0"], box["y0"], box["side"], flip=False)
            if g["mode"] != "pair" or (tgt["m1"] > 0.5 and tgt["m2"] > 0.5):
                break
        x0, y0, side = box["x0"], box["y0"], box["side"]
        x64 = bd.warp_source_crop_x64(cache[g["image"]], x0, y0, side, augment=False, flip=False)
        xs.append(x64)
        roles = bd.screen_eye_roles(g)
        meta.append({
            "image": g["image"], "mode": g["mode"], "width": g["width"], "height": g["height"],
            "x0": x0, "y0": y0, "side": side, "proxy_iod": box["proxy_iod"],
            "ratio_side_over_iod": box["ratio_side_over_iod"],
            "target_p1": tgt["p1"], "target_p2": tgt["p2"], "target_p3": tgt["p3"],
            "m1": tgt["m1"], "m2": tgt["m2"], "m3": tgt["m3"],
            "single_role": ("P1" if "P1" in roles else "P2") if g["mode"] == "single" else None,
            "label_quality": g.get("label_quality", ""), "reviewer": g.get("reviewer", ""),
        })
    return np.stack(xs, axis=0), meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=R3 / "dataset" / "same_domain_val.csv")
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--tlow", type=float, default=0.4928)
    ap.add_argument("--thigh", type=float, default=0.8)
    ap.add_argument("--out-json", type=Path, default=R3 / "reports" / "same_domain_eval.json")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    base = {"checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "manifest": str(args.manifest), "thresholds": {"tlow": args.tlow, "thigh": args.thigh}}
    if not args.manifest.exists():
        payload = {**base, "status": "ANNOTATIONS_MISSING",
                   "note": "同域标注尚未提供；未训练/未评测同域留出集（不伪造标签）。"}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": "ANNOTATIONS_MISSING", "out": str(args.out_json)}, ensure_ascii=False))
        return 0
    groups = load_same_domain_groups(args.manifest)
    if not groups:
        payload = {**base, "status": "ANNOTATIONS_EMPTY"}
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False)); return 0
    specs = args.model or []
    if not specs:
        raise SystemExit("provide at least one --model TAG=weights_dir_or_ckpt")
    specs_map = {}
    for item in specs:
        tag, spec = item.split("=", 1)
        specs_map[tag] = spec
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = bd.preload_images([g["image"] for g in groups], cache_file=None, n_threads=10)
    x, meta = build_eval_crops(groups, cache)
    payload = {**base, "status": "OK", "n_images": len(groups),
               "n_pair": sum(g["mode"] == "pair" for g in groups),
               "n_single": sum(g["mode"] == "single" for g in groups),
               "models": {}}
    for tag, spec in specs_map.items():
        model, model_meta = load_model_from_spec(spec, device)
        out = ev.run_x64_batches(model, x, device, args.batch_size)
        p1 = out["p_raw"][:, 0:2] / 256.0
        p2 = out["p_raw"][:, 2:4] / 256.0
        scores = out["score"]
        pair_err, pair_side, single_err, single_side = [], [], [], []
        pred_rows = []
        for i, m in enumerate(meta):
            side = float(m["side"])
            if m["mode"] == "pair":
                t1 = np.asarray(m["target_p1"]) / 256.0
                t2 = np.asarray(m["target_p2"]) / 256.0
                e1 = math.hypot(p1[i, 0] - t1[0], p1[i, 1] - t1[1])
                e2 = math.hypot(p2[i, 0] - t2[0], p2[i, 1] - t2[1])
                pair_err += [e1, e2]; pair_side += [side, side]
                pred_rows.append({"image": m["image"], "mode": "pair", "e1_grid_px": e1, "e2_grid_px": e2,
                                  "score": float(scores[i])})
            else:
                role = m["single_role"]
                t = np.asarray(m["target_p1"] if role == "P1" else m["target_p2"]) / 256.0
                p = p1[i] if role == "P1" else p2[i]
                e = math.hypot(p[0] - t[0], p[1] - t[1])
                single_err.append(e); single_side.append(side)
                pred_rows.append({"image": m["image"], "mode": "single", "role": role,
                                  "e_grid_px": e, "score": float(scores[i])})
        all_err = np.asarray(pair_err + single_err, dtype=np.float64)
        all_side = np.asarray(pair_side + single_side, dtype=np.float64)
        block = {
            "model": model_meta,
            "n_eye_points": int(all_err.size),
            "all_eyes": ev.error_stats(all_err, all_side),
            "score": summarize_scores(scores, args.tlow, args.thigh),
        }
        if pair_err:
            block["pair_eyes"] = ev.error_stats(np.asarray(pair_err), np.asarray(pair_side))
        if single_err:
            block["single_eyes"] = ev.error_stats(np.asarray(single_err), np.asarray(single_side))
        payload["models"][tag] = block
        pred_csv = args.out_json.parent / f"same_domain_val_predictions_{tag}.csv"
        if pred_rows:
            fields = []
            for pr in pred_rows:
                for k in pr:
                    if k not in fields:
                        fields.append(k)
            with pred_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(pred_rows)
            block["per_image_csv"] = str(pred_csv)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "OK", "n_images": len(groups),
                      "metrics": {t: {"mean": v["all_eyes"]["mean_grid_px"],
                                      "median": v["all_eyes"]["median_grid_px"],
                                      "hit3": v["all_eyes"]["hit@3_grid_px"],
                                      "hit5": v["all_eyes"]["hit@5_grid_px"],
                                      "score_mean": v["score"]["mean"],
                                      "count_ge_tlow": v["score"]["count_ge_tlow"],
                                      "count_ge_thigh": v["score"]["count_ge_thigh"]}
                                  for t, v in payload["models"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
