#!/usr/bin/env python3
"""Mine top-scoring R3 hard negatives from train-only camera/UI pools.

Never mines the held-out 3 camera frames or textui_val.csv. Outputs combined
negative pools for a calibration training stage and a JSON report.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\Agent")
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
SCRIPTS = R3 / "scripts"
sys.path.insert(0, str(SCRIPTS))
import r3_data as bd  # noqa: E402
import r3_eval as ev  # noqa: E402
from r3_camera_eval import load_model_from_spec, summarize_scores, build_textui_crops  # noqa: E402


def read_rows(path: Path) -> tuple[list[dict], list[str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), list(rd.fieldnames or [])


def write_rows(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def combine_dedup(base: list[dict], extra: list[dict], key_fields: list[str]) -> tuple[list[dict], list[str]]:
    fields = list(base[0].keys()) if base else list(extra[0].keys())
    for r in extra:
        for k in r:
            if k not in fields:
                fields.append(k)
    seen = set(); out = []
    for r in base + extra:
        key = tuple(round(float(r[k]), 3) if k in ("cx", "cy") else (int(float(r[k])) if k == "side" else str(r[k])) for k in key_fields)
        if key in seen:
            continue
        seen.add(key)
        out.append({k: r.get(k, "") for k in fields})
    return out, fields


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-spec", required=True, help="ckpt:<path> or weights dir")
    ap.add_argument("--model-tag", default="r3")
    ap.add_argument("--top-camera", type=int, default=500)
    ap.add_argument("--top-aux", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--out-dataset", type=Path, default=R3 / "dataset")
    ap.add_argument("--out-report", type=Path, default=R3 / "reports" / "mined_hardneg_r3.json")
    args = ap.parse_args()
    ds = Path(args.out_dataset); ds.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model_from_spec(args.model_spec, device)
    tag = args.model_tag
    print(f"device={device} model={args.model_spec} tag={tag}", flush=True)
    report = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "model_spec": args.model_spec, "model_meta": meta, "model_tag": tag,
              "thresholds": {"tlow": 0.4928, "thigh": 0.8},
              "leakage_guard": "main camera mining uses split=train only; heldout val frame candidates and textui_val never used"}

    # ---- main 13-frame candidates (train split only for mining) ----
    main_rows_all, main_fields = read_rows(R3 / "dataset" / "camera_candidates_all.csv")
    main_rows = [r for r in main_rows_all if str(r.get("coverage_ok", "")).lower() == "true"]
    cf = bd.CameraFrames()
    xs, kept = [], []
    for r in main_rows:
        try:
            crop = cf.crop(r["sample"], float(r["cx"]), float(r["cy"]), int(r["side"]))
        except Exception:
            continue
        xs.append(bd.camera_crop_x64(crop, augment=False, rng=None, flip=False, aug_strength=0.0))
        kept.append(r)
    out = ev.run_x64_batches(model, np.stack(xs, axis=0), device, args.batch_size)
    scores = out["score"]
    train_idx = [i for i, r in enumerate(kept) if str(r.get("split", "")).strip().lower() == "train"]
    train_idx.sort(key=lambda i: float(scores[i]), reverse=True)
    mined_idx = train_idx[:args.top_camera]
    mined_main = [{**kept[i], f"score_{tag}": f"{float(scores[i]):.6f}"} for i in mined_idx]
    mined_main_fields = main_fields + [f"score_{tag}"]
    write_rows(ds / "mined_r3_camera_top.csv", mined_main, mined_main_fields)
    base_cam, base_cam_fields = read_rows(R3 / "dataset" / "camera_neg_train_r2b.csv")
    calib_cam, calib_cam_fields = combine_dedup(base_cam, mined_main, ["sample", "cx", "cy", "side"])
    write_rows(ds / "camera_neg_train_r3_calib.csv", calib_cam, calib_cam_fields)
    # Keep a clean label-free training file too (without score column).
    clean_fields = [f for f in calib_cam_fields if not f.startswith("score_")]
    write_rows(ds / "mined_r3_camera_top_clean.csv", [{k: r.get(k, "") for k in clean_fields} for r in mined_main], clean_fields)
    report["camera_main"] = {
        "evaluated": len(kept), "train_evaluated": len(train_idx),
        "mined_top_n": len(mined_main),
        "score_all": summarize_scores(scores, 0.4928, 0.8),
        "score_train": summarize_scores(scores[train_idx], 0.4928, 0.8),
        "top10": [{"sample": r["sample"], "cx": r["cx"], "cy": r["cy"], "side": r["side"],
                   "kind": r["kind"], "contains_eye": r["contains_eye"],
                   "score": float(r[f"score_{tag}"])} for r in mined_main[:10]],
        "base_rows": len(base_cam), "calib_pool_rows": len(calib_cam),
    }

    # ---- aux 8-frame candidates ----
    aux_rows, aux_fields = read_rows(R3 / "dataset" / "camera_aux_neg.csv")
    af = bd.AuxFrames()
    xs_aux, kept_aux = [], []
    for r in aux_rows:
        frame = r.get("frame") or Path(r.get("path", "")).stem
        if frame not in af.frames:
            continue
        xs_aux.append(bd.camera_crop_x64(af.crop(frame, float(r["cx"]), float(r["cy"]), int(r["side"])),
                                         augment=False, rng=None, flip=False, aug_strength=0.0))
        rr = dict(r); rr["frame"] = frame
        kept_aux.append(rr)
    aout = ev.run_x64_batches(model, np.stack(xs_aux, axis=0), device, args.batch_size)
    asc = aout["score"]
    aidx = sorted(range(len(kept_aux)), key=lambda i: float(asc[i]), reverse=True)[:args.top_aux]
    mined_aux = [{**kept_aux[i], f"score_{tag}": f"{float(asc[i]):.6f}"} for i in aidx]
    mined_aux_fields = aux_fields + [f"score_{tag}"]
    write_rows(ds / "mined_r3_aux_top.csv", mined_aux, mined_aux_fields)
    base_aux, base_aux_fields = read_rows(R3 / "dataset" / "camera_aux_neg_r2b.csv")
    calib_aux, calib_aux_fields = combine_dedup(base_aux, mined_aux, ["frame", "cx", "cy", "side"])
    write_rows(ds / "camera_aux_neg_r3_calib.csv", calib_aux, calib_aux_fields)
    report["camera_aux"] = {
        "evaluated": len(kept_aux), "mined_top_n": len(mined_aux),
        "score_all": summarize_scores(asc, 0.4928, 0.8),
        "top10": [{"frame": r["frame"], "cx": r["cx"], "cy": r["cy"], "side": r["side"],
                   "kind": r["kind"], "score": float(r[f"score_{tag}"])} for r in mined_aux[:10]],
        "base_rows": len(base_aux), "calib_pool_rows": len(calib_aux),
    }

    # ---- text/UI pools (train scored; val/stress report-only) ----
    def score_textui(path: Path) -> tuple[list[dict], np.ndarray]:
        rows, _ = read_rows(path)
        imgs = sorted(set(r["image"] for r in rows))
        cache = bd.preload_images(imgs, cache_file=None, n_threads=10)
        x = build_textui_crops(rows, cache)
        o = ev.run_x64_batches(model, x, device, args.batch_size)
        return rows, o["score"]
    tr_rows, tr_sc = score_textui(R3 / "dataset" / "textui_train.csv")
    order = sorted(range(len(tr_rows)), key=lambda i: float(tr_sc[i]), reverse=True)
    tr_fields = list(tr_rows[0].keys()) + [f"score_{tag}"]
    tr_sorted = [{**tr_rows[i], f"score_{tag}": f"{float(tr_sc[i]):.6f}"} for i in order]
    write_rows(ds / "textui_train_r3_calib.csv", tr_sorted, tr_fields)
    report["textui_train"] = {
        "n": len(tr_rows), "score": summarize_scores(tr_sc, 0.4928, 0.8),
        "top10": [{"kind": r["kind"], "side": r["side"], "image": r["image"],
                   "x0": r["x0"], "y0": r["y0"], "score": float(r[f"score_{tag}"])} for r in tr_sorted[:10]],
        "output": str(ds / "textui_train_r3_calib.csv"),
    }
    for label, fname in (("textui_val", "textui_val.csv"), ("textui_real_stress", "textui_real_stress.csv")):
        p = R3 / "dataset" / fname
        if p.exists():
            rows_v, sc_v = score_textui(p)
            report[label] = {"n": len(rows_v), "score": summarize_scores(sc_v, 0.4928, 0.8),
                             "used_for_mining": False}
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k in ("camera_main", "camera_aux", "textui_train", "textui_val")},
                     ensure_ascii=False, indent=2)[:4000], flush=True)
    print(f"wrote {args.out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
