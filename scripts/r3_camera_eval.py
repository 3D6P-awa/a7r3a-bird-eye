#!/usr/bin/env python3
"""R3 camera-domain candidate-stream evaluation at runtime thresholds (0.4928/0.8).

Supports packed candidate weight directories and R3 checkpoints. Reports main
13-frame / held-out 3-frame / auxiliary 8-frame streams plus synthetic held-out
text/UI negatives. PC-only; no camera, no Flash, no R1/R2 writes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
R1 = ROOT / "backbone_work" / "bird_eye_train_20261229"
SCRIPTS = R3 / "scripts"
WEIGHTS_DIR = ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"
DEFAULT_R2_WEIGHTS = R2 / "work" / "bird_eye_stage74_r2_weights"
DEFAULT_R2_CALIB_WEIGHTS = R2 / "work" / "r2b_calib_best_weights"

sys.path.insert(0, str(SCRIPTS))
import r3_data as bd  # noqa: E402
import r3_eval as ev  # noqa: E402
import r3_stage74 as st  # noqa: E402


def load_model_from_spec(spec: str, device):
    if spec == "original":
        spec = str(WEIGHTS_DIR)
    if spec.startswith("ckpt:"):
        path = Path(spec[5:])
        ck = torch.load(path, map_location="cpu", weights_only=False)
        mode = ck.get("trainable_mode") or ck.get("args", {}).get("trainable", "n4n5_n6")
        model = st.build_model(WEIGHTS_DIR, trainable_mode=mode, device=device, zero_angles=True)
        named = dict(model.named_parameters())
        loaded = 0
        for name, val in ck["params"].items():
            if name in named:
                with torch.no_grad():
                    named[name].copy_(val.float())
                loaded += 1
        if loaded == 0:
            raise RuntimeError(f"checkpoint {path} loaded zero parameters")
        model.eval()
        return model, {"kind": "checkpoint", "path": str(path), "mode": mode,
                       "epoch": ck.get("epoch"), "loaded_params": loaded}
    wdir = Path(spec)
    if not (wdir / "manifest.json").exists():
        raise FileNotFoundError(f"weights dir has no manifest.json: {wdir}")
    model = st.build_model(wdir, trainable_mode="n6_18", device=device, zero_angles=False).eval()
    return model, {"kind": "weights_dir", "path": str(wdir)}


def summarize_scores(scores: np.ndarray, tlow: float, thigh: float) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    if not s.size:
        return {"n": 0}
    return {
        "n": int(s.size), "min": float(s.min()), "max": float(s.max()),
        "mean": float(s.mean()), "median": float(np.percentile(s, 50)),
        "p90": float(np.percentile(s, 90)), "p95": float(np.percentile(s, 95)),
        "p99": float(np.percentile(s, 99)),
        "count_ge_tlow": int((s >= tlow).sum()), "frac_ge_tlow": float((s >= tlow).mean()),
        "count_ge_thigh": int((s >= thigh).sum()), "frac_ge_thigh": float((s >= thigh).mean()),
        "count_ge_0.6": int((s >= 0.6).sum()), "count_ge_0.9": int((s >= 0.9).sum()),
    }


def stream_metrics(rows: list[dict], scores: np.ndarray, key: str, tlow: float, thigh: float) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    cand = summarize_scores(s, tlow, thigh)
    by_frame: dict[str, list[float]] = defaultdict(list)
    for r, v in zip(rows, s):
        by_frame[str(r[key])].append(float(v))
    fmax = {k: max(v) for k, v in by_frame.items()}
    fvals = np.asarray(list(fmax.values()), dtype=np.float64) if fmax else np.zeros(0)
    frame = {
        "n_frames": len(by_frame), "frame_max_scores": fmax,
        "max_score": float(fvals.max()) if fvals.size else None,
        "mean_of_frame_max": float(fvals.mean()) if fvals.size else None,
        "frames_ge_tlow": int((fvals >= tlow).sum()),
        "frames_ge_thigh": int((fvals >= thigh).sum()),
        "frame_trigger_rate_ge_tlow": float((fvals >= tlow).mean()) if fvals.size else None,
        "frame_trigger_rate_ge_thigh": float((fvals >= thigh).mean()) if fvals.size else None,
    }
    # Candidate-level accept simulation with previous score = 0.
    accepted = s[(s >= tlow) | (s >= thigh)] if s.size else s
    accept_sim = {
        "tlow": tlow, "thigh": thigh,
        "logic": "(score>=Tlow && score>prev.score) || (score>=Thigh); prev initialised 0; candidate-level",
        "n_ge_tlow": int((s >= tlow).sum()), "n_ge_thigh": int((s >= thigh).sum()),
        "n_candidates_accepted_if_prev0": int(accepted.size),
    }
    # Ordered-frame diagnostic is not a continuous hardware trajectory.
    prev = 0.0
    accepted_frames = []
    for k in sorted(fmax):
        v = fmax[k]
        if (v >= tlow and v > prev) or (v >= thigh):
            accepted_frames.append(k)
            prev = max(prev, v)
    return {
        "candidate": cand, "frame": frame, "accept_sim": accept_sim,
        "ordered_frame_sim": {
            "note": "diagnostic only: distinct capture frames sorted lexicographically, not a continuous hardware sequence",
            "n_frames_accepted": len(accepted_frames), "accepted_frames": accepted_frames,
            "final_prev_score": prev,
        },
    }


def eval_crops(models: dict, x_np: np.ndarray, device, batch_size: int) -> dict[str, np.ndarray]:
    out = {}
    for tag, model in models.items():
        res = ev.run_x64_batches(model, x_np, device, batch_size)
        out[tag] = res
    return out


def build_textui_crops(rows: list[dict], cache: dict[str, np.ndarray]) -> np.ndarray:
    xs = []
    for r in rows:
        img = cache[r["image"]]
        x0, y0, side = float(r.get("x0", 0.0)), float(r.get("y0", 0.0)), float(r["side"])
        xs.append(bd.warp_source_crop_x64(img, x0, y0, side, augment=False))
    return np.stack(xs, axis=0) if xs else np.zeros((0, 64, 64), dtype=np.float32)


def write_score_csv(path: Path, rows: list[dict], base_fields: list[str], scores: dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = base_fields + [f"score_{t}" for t in scores]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows):
            d = {k: r.get(k, "") for k in base_fields}
            for t in scores:
                d[f"score_{t}"] = float(scores[t][i])
            w.writerow(d)
    return str(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[],
                    help="TAG=SPEC; SPEC is a weights dir, ckpt:<path>, or 'original' for factory weights")
    ap.add_argument("--tlow", type=float, default=0.4928)
    ap.add_argument("--thigh", type=float, default=0.8)
    ap.add_argument("--time-window-ms", type=int, default=0)
    ap.add_argument("--main-csv", type=Path, default=R3 / "dataset" / "camera_candidates_all.csv")
    ap.add_argument("--aux-csv", type=Path, default=R3 / "dataset" / "camera_aux_neg.csv")
    ap.add_argument("--textui-val-csv", type=Path, default=R3 / "dataset" / "textui_val.csv")
    ap.add_argument("--textui-real-csv", type=Path, default=R3 / "dataset" / "textui_real_stress.csv")
    ap.add_argument("--out-json", type=Path, default=R3 / "reports" / "camera_stream_metrics.json")
    ap.add_argument("--report-dir", type=Path, default=R3 / "reports")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--limit-main", type=int, default=0)
    ap.add_argument("--limit-aux", type=int, default=0)
    args = ap.parse_args()
    report_dir = Path(args.report_dir); report_dir.mkdir(parents=True, exist_ok=True)
    specs = list(args.model)
    if not specs:
        specs = [f"original={WEIGHTS_DIR}", f"r2={DEFAULT_R2_WEIGHTS}"]
        if DEFAULT_R2_CALIB_WEIGHTS.exists():
            specs.append(f"r2calib={DEFAULT_R2_CALIB_WEIGHTS}")
    tags, specs_map = [], {}
    for item in specs:
        if "=" not in item:
            raise SystemExit(f"--model expects TAG=SPEC, got {item!r}")
        tag, spec = item.split("=", 1)
        if tag in specs_map:
            raise SystemExit(f"duplicate model tag {tag!r}")
        tags.append(tag); specs_map[tag] = spec
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} models={tags} tlow={args.tlow} thigh={args.thigh} window_ms={args.time_window_ms}", flush=True)
    models, model_meta = {}, {}
    for tag in tags:
        spec = "original" if specs_map[tag] == "original" else specs_map[tag]
        if spec == "original":
            wdir = WEIGHTS_DIR
            model = st.build_model(wdir, trainable_mode="n6_18", device=device, zero_angles=False).eval()
            models[tag] = model; model_meta[tag] = {"kind": "factory", "path": str(wdir)}
        else:
            models[tag], model_meta[tag] = load_model_from_spec(spec, device)

    # ---------------- main 13-frame stream ----------------
    all_rows = bd.read_csv(args.main_csv)
    rows = [r for r in all_rows if str(r.get("coverage_ok", "")).lower() == "true"]
    if args.limit_main:
        rows = rows[:args.limit_main]
    cf = bd.CameraFrames()
    xs, kept = [], []
    for r in rows:
        try:
            crop = cf.crop(r["sample"], float(r["cx"]), float(r["cy"]), int(r["side"]))
        except Exception as exc:
            print("skip uncovered", r.get("sample"), r.get("cx"), r.get("cy"), r.get("side"), exc, flush=True)
            continue
        xs.append(bd.camera_crop_x64(crop, augment=False, rng=None, flip=False, aug_strength=0.0))
        kept.append(r)
    x_np = np.stack(xs, axis=0)
    print(f"main rows csv={len(all_rows)} evaluated={len(kept)} shape={x_np.shape}", flush=True)
    outs = eval_crops(models, x_np, device, args.batch_size)
    scores_main = {t: outs[t]["score"] for t in tags}
    fields_main = ["sample", "split", "frame_kind", "b0_w", "b0_h", "cx", "cy", "side", "kind",
                   "contains_eye", "left", "top", "clamped"]
    main_csv_out = write_score_csv(report_dir / "camera_candidate_scores_r3.csv", kept, fields_main, scores_main)
    main_metrics = {"n_rows_csv": len(all_rows), "n_rows_evaluated": len(kept),
                    "n_skipped_uncovered": len(rows) - len(kept)}
    subsets = {
        "all_13": lambda r: True,
        "train_10": lambda r: r["split"] == "train",
        "val_3_heldout": lambda r: r["split"] == "val",
        "full_b0_frames": lambda r: r["frame_kind"] == "full_b0",
        "window_frames": lambda r: r["frame_kind"] == "window",
        "contains_eye_true": lambda r: str(r["contains_eye"]).lower() == "true",
        "contains_eye_false": lambda r: str(r["contains_eye"]).lower() == "false",
        "coarse64": lambda r: "coarse64" in r["kind"],
        "table_grid": lambda r: "table_grid" in r["kind"],
        "grid3x3": lambda r: "grid3x3" in r["kind"],
        "anchor_prior": lambda r: "anchor_prior" in r["kind"],
    }
    for sname, pred in subsets.items():
        idx = [i for i, r in enumerate(kept) if pred(r)]
        if not idx:
            continue
        block = {"n": len(idx)}
        for tag in tags:
            block[tag] = stream_metrics([kept[i] for i in idx], scores_main[tag][idx], "sample", args.tlow, args.thigh)
        main_metrics[sname] = block
    main_metrics["per_candidate_csv"] = main_csv_out

    # ---------------- native selected ROIs ----------------
    native_x, native_rows = [], []
    for name, f in sorted(cf.frames.items()):
        cx, cy, rw, rh = [int(x) for x in f["meta"]["param"]["roi"]]
        crop = cf.crop(name, cx, cy, rw)
        native_x.append(bd.camera_crop_x64(crop, augment=False, rng=None, flip=False, aug_strength=0.0))
        native_rows.append({"sample": name, "split": "val" if name in bd.CAMERA_HELDOUT else "train",
                            "cx": cx, "cy": cy, "side": rw})
    native_out = eval_crops(models, np.stack(native_x, axis=0), device, args.batch_size)
    native_metrics = {"n": len(native_rows),
                      "note": "native-selected cat/dog/UI ROIs are non-bird negatives; lower is better"}
    native_scores = {t: native_out[t]["score"] for t in tags}
    for tag in tags:
        native_metrics[tag] = summarize_scores(native_scores[tag], args.tlow, args.thigh)
        native_metrics[tag]["scores"] = {r["sample"]: float(s) for r, s in zip(native_rows, native_scores[tag])}
    main_metrics["native_selected_rois"] = native_metrics
    native_csv = write_score_csv(report_dir / "camera_native_roi_scores_r3.csv", native_rows,
                                 ["sample", "split", "cx", "cy", "side"], native_scores)
    main_metrics["native_selected_rois"]["per_roi_csv"] = native_csv

    # ---------------- auxiliary 8-frame stream ----------------
    aux_rows = bd.read_csv(args.aux_csv)
    if args.limit_aux:
        aux_rows = aux_rows[:args.limit_aux]
    aux_frames = bd.AuxFrames()
    img_cache = {}
    xs_aux, kept_aux = [], []
    for r in aux_rows:
        frame = r.get("frame") or Path(r.get("path", "")).stem
        if frame not in aux_frames.frames:
            continue
        crop = aux_frames.crop(frame, float(r["cx"]), float(r["cy"]), int(r["side"]))
        xs_aux.append(bd.camera_crop_x64(crop, augment=False, rng=None, flip=False, aug_strength=0.0))
        rr = dict(r); rr["frame"] = frame
        kept_aux.append(rr)
    aux_x = np.stack(xs_aux, axis=0)
    aux_out = eval_crops(models, aux_x, device, args.batch_size)
    scores_aux = {t: aux_out[t]["score"] for t in tags}
    aux_metrics = {"n_rows": len(aux_rows), "n_evaluated": len(kept_aux),
                   "n_frames": len(set(r["frame"] for r in kept_aux))}
    for tag in tags:
        aux_metrics[tag] = stream_metrics(kept_aux, scores_aux[tag], "frame", args.tlow, args.thigh)
    aux_csv = write_score_csv(report_dir / "camera_aux_scores_r3.csv", kept_aux,
                              ["frame", "cx", "cy", "side", "kind"], scores_aux)
    aux_metrics["per_candidate_csv"] = aux_csv
    main_metrics["aux_full_frame"] = aux_metrics

    # ---------------- text/UI held-out + real stress ----------------
    def eval_textui(csv_path: Path, label: str) -> dict:
        if not csv_path.exists():
            return {"status": "MISSING", "csv": str(csv_path)}
        tr = bd.read_csv(csv_path)
        if not tr:
            return {"status": "EMPTY", "csv": str(csv_path)}
        imgs = sorted(set(r["image"] for r in tr))
        cache = bd.preload_images(imgs, cache_file=None, n_threads=10)
        xt = build_textui_crops(tr, cache)
        to = eval_crops(models, xt, device, args.batch_size)
        sc = {t: to[t]["score"] for t in tags}
        out = {"status": "OK", "csv": str(csv_path), "n": len(tr),
               "n_images": len(set(r["image"] for r in tr)),
               "kinds": {k: sum(r.get("kind") == k for r in tr) for k in sorted({r.get("kind") for r in tr})}}
        for tag in tags:
            out[tag] = summarize_scores(sc[tag], args.tlow, args.thigh)
        out["per_crop_csv"] = write_score_csv(report_dir / f"textui_{label}_scores_r3.csv", tr,
                                              ["image", "x0", "y0", "side", "source", "kind", "split"], sc)
        return out
    textui_val = eval_textui(args.textui_val_csv, "val")
    textui_real = eval_textui(args.textui_real_csv, "real_stress")

    # Comparison convenience vs an R2 tag if present.
    comparisons = {}
    if "r2" in tags:
        for sname in ("all_13", "train_10", "val_3_heldout", "full_b0_frames", "window_frames"):
            if sname not in main_metrics:
                continue
            comparisons[sname] = {}
            b = main_metrics[sname]["r2"]
            for tag in tags:
                if tag == "r2":
                    continue
                a = main_metrics[sname][tag]
                comparisons[sname][tag] = {
                    "r2_max": b["frame"]["max_score"], "candidate_max": a["frame"]["max_score"],
                    "r2_count_ge_tlow": b["candidate"]["count_ge_tlow"],
                    "candidate_count_ge_tlow": a["candidate"]["count_ge_tlow"],
                    "r2_count_ge_thigh": b["candidate"]["count_ge_thigh"],
                    "candidate_count_ge_thigh": a["candidate"]["count_ge_thigh"],
                    "r2_frames_ge_tlow": b["frame"]["frames_ge_tlow"],
                    "candidate_frames_ge_tlow": a["frame"]["frames_ge_tlow"],
                }
        if "r2" in aux_metrics:
            comparisons["aux_full_frame"] = {}
            b = aux_metrics["r2"]
            for tag in tags:
                if tag == "r2":
                    continue
                a = aux_metrics[tag]
                comparisons["aux_full_frame"][tag] = {
                    "r2_max": b["frame"]["max_score"], "candidate_max": a["frame"]["max_score"],
                    "r2_count_ge_tlow": b["candidate"]["count_ge_tlow"],
                    "candidate_count_ge_tlow": a["candidate"]["count_ge_tlow"],
                    "r2_count_ge_thigh": b["candidate"]["count_ge_thigh"],
                    "candidate_count_ge_thigh": a["candidate"]["count_ge_thigh"],
                    "r2_frames_ge_tlow": b["frame"]["frames_ge_tlow"],
                    "candidate_frames_ge_tlow": a["frame"]["frames_ge_tlow"],
                }
        comparisons["textui_val"] = {}
        for tag in tags:
            if tag == "r2" or not isinstance(textui_val.get(tag), dict):
                continue
            comparisons["textui_val"][tag] = {
                "r2_count_ge_tlow": textui_val["r2"].get("count_ge_tlow"),
                "candidate_count_ge_tlow": textui_val[tag].get("count_ge_tlow"),
                "r2_count_ge_thigh": textui_val["r2"].get("count_ge_thigh"),
                "candidate_count_ge_thigh": textui_val[tag].get("count_ge_thigh"),
            }
    payload = {
        "scope": "R3 camera-domain candidate stream; PC offline; runtime thresholds",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "thresholds": {"tlow": args.tlow, "thigh": args.thigh, "time_window_ms": args.time_window_ms},
        "models": {t: {"spec": specs_map[t], **model_meta[t]} for t in tags},
        "main": main_metrics,
        "comparisons_vs_r2": comparisons,
        "textui_val": textui_val,
        "textui_real_stress": textui_real,
    }
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_json}", flush=True)
    for sname in ("all_13", "train_10", "val_3_heldout", "full_b0_frames", "window_frames"):
        if sname not in main_metrics:
            continue
        for tag in tags:
            c = main_metrics[sname][tag]["candidate"]; fr = main_metrics[sname][tag]["frame"]
            print(f"{sname:15s} {tag:10s} n={c['n']} max={c['max']:.4f} "
                  f">=Tlow={c['count_ge_tlow']} ({c['frac_ge_tlow']*100:.2f}%) "
                  f">=Thigh={c['count_ge_thigh']} frames>=Tlow={fr['frames_ge_tlow']}/{fr['n_frames']} "
                  f"frames>=Thigh={fr['frames_ge_thigh']}/{fr['n_frames']}", flush=True)
    for tag in tags:
        c = aux_metrics[tag]["candidate"]; fr = aux_metrics[tag]["frame"]
        print(f"{'aux_8':15s} {tag:10s} n={c['n']} max={c['max']:.4f} >=Tlow={c['count_ge_tlow']} "
              f">=Thigh={c['count_ge_thigh']} frames>=Tlow={fr['frames_ge_tlow']}/{fr['n_frames']}", flush=True)
    if textui_val.get("status") == "OK":
        for tag in tags:
            c = textui_val[tag]
            print(f"{'textui_val':15s} {tag:10s} n={c['n']} max={c['max']:.4f} >=Tlow={c['count_ge_tlow']} "
                  f">=Thigh={c['count_ge_thigh']} ({c['frac_ge_thigh']*100:.2f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
