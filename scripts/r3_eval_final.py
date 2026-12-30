#!/usr/bin/env python3
"""Final R3 PC evaluation on the shared CUB/local bundle, candidate parity
against frozen Stage74 reference, per-row predictions, and example figures.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
R1 = ROOT / "backbone_work" / "bird_eye_train_20261229"
SCRIPTS = R3 / "scripts"
WEIGHTS_DIR = ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"
R1_WEIGHTS_DIR = R1 / "work" / "bird_eye_stage74_r1_weights"
CUB = ROOT / "af-train-data" / "cub200_part"
LOCAL = ROOT / "af-train-data" / "native-aed-20261225" / "dataset"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(R1 / "reference"))
import r3_data as bd  # noqa: E402
import r3_eval as ev  # noqa: E402
import r3_stage74 as st  # noqa: E402


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_cache(cache_file: Path, required: list[str]) -> dict:
    import pickle
    required = [str(Path(p)) for p in required]
    with Path(cache_file).open("rb") as f:
        cache = pickle.load(f)
    assert all(p in cache for p in required)
    return cache


def predict_rows(model, rows: list[dict], cache, annot, device, batch_size=256) -> list[dict]:
    xs, metas = ev.build_crops_for_manifest(rows, cache, annot)
    out = ev.run_x64_batches(model, xs, device, batch_size)
    res = []
    for i, m in enumerate(metas):
        p1 = out["p_raw"][i, 0:2] / 256.0
        p2 = out["p_raw"][i, 2:4] / 256.0
        p3 = out["p3_raw"][i] / 256.0
        tx, ty = m["target_raw"][0] / 256.0, m["target_raw"][1] / 256.0
        e1 = math.hypot(p1[0] - tx, p1[1] - ty)
        e2 = math.hypot(p2[0] - tx, p2[1] - ty)
        e_des = e1 if m["designated_head"] == "P1" else e2
        e_anat = e1 if m["anatomical_head"] == "P1" else e2
        side = m["side"]
        res.append({
            "image": m["image"], "eye_label": m["eye_label"],
            "eye_x": m["eye_x"], "eye_y": m["eye_y"],
            "x0": m["x0"], "y0": m["y0"], "side": side,
            "designated_head": m["designated_head"], "anatomical_head": m["anatomical_head"],
            "head_rule": m["head_rule"],
            "target_grid_offset": [tx, ty],
            "p1_grid_offset": p1.tolist(), "p2_grid_offset": p2.tolist(),
            "p3_grid_offset": p3.tolist(),
            "e1_grid_px": e1, "e2_grid_px": e2,
            "screen_designated_grid_px": e_des, "anatomical_designated_grid_px": e_anat,
            "best_grid_px": min(e1, e2),
            "e1_abs_px": e1 * side / 64.0, "e2_abs_px": e2 * side / 64.0,
            "score": float(out["score"][i]), "angle_raw": out["angle_raw"][i].tolist(),
        })
    return res


def draw_example(bgr: np.ndarray, box: dict, points: list[dict], title: str, size: int = 256) -> np.ndarray:
    x0, y0, side = float(box["x0"]), float(box["y0"]), float(box["side"])
    H, W = bgr.shape[:2]
    xs = np.clip(x0 + np.arange(size) * (side / size), 0, W - 1).astype(np.int32)
    ys = np.clip(y0 + np.arange(size) * (side / size), 0, H - 1).astype(np.int32)
    crop = cv2.resize(bgr[np.ix_(ys, xs)], (size, size), interpolation=cv2.INTER_LINEAR)
    for pt in points:
        u = (pt["x"] - x0) / side * size; v = (pt["y"] - y0) / side * size
        if -20 <= u <= size + 20 and -20 <= v <= size + 20:
            col = pt.get("color", (0, 255, 0)); r = pt.get("radius", 4)
            cx, cy = int(round(u)), int(round(v))
            if pt.get("cross", False):
                cv2.line(crop, (cx - 7, cy), (cx + 7, cy), col, 2); cv2.line(crop, (cx, cy - 7), (cx, cy + 7), col, 2)
            else:
                cv2.circle(crop, (cx, cy), r, col, 2)
            if pt.get("label"):
                cv2.putText(crop, pt["label"], (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    bar = np.zeros((26, size, 3), dtype=np.uint8)
    cv2.putText(bar, title[:44], (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([bar, crop])


def raw_to_src(raw_offset_grid, box):
    return (box["x0"] + box["side"] / 2.0 + float(raw_offset_grid[0]) / 64.0 * box["side"],
            box["y0"] + box["side"] / 2.0 + float(raw_offset_grid[1]) / 64.0 * box["side"])


def candidate_parity(weights_dir: Path, device, cache) -> dict:
    """PyTorch candidate weights vs frozen Stage74 reference on hardware13 + 8 CUB crops."""
    import sa_aed_pc_model_stage74_numpy2compat as m74
    m74.WEIGHTS_DIR = Path(weights_dir)
    manifest = json.loads((Path(weights_dir) / "manifest.json").read_text(encoding="utf-8"))
    model = st.build_model(weights_dir, trainable_mode="n6_18", device=device, zero_angles=False).eval()
    cf = bd.CameraFrames()
    rows = []
    for name, f in sorted(cf.frames.items()):
        cx, cy, rw, rh = [int(x) for x in f["meta"]["param"]["roi"]]
        crop = cf.crop(name, cx, cy, rw)
        rows.append(("hardware13", name, crop))
    val_rows = bd.load_manifest_rows(CUB / "dataset" / "cub_eye_val_all.csv")
    cnt = 0
    for r in val_rows:
        gray = cache[r["image"]]; H_, W_ = gray.shape
        x0, y0, side = r["_x0"], r["_y0"], r["_side"]
        if x0 < 0 or y0 < 0 or x0 + side > W_ or y0 + side > H_:
            continue
        rows.append(("cub_val_crop", r["image"], gray[y0:y0 + side, x0:x0 + side].copy()))
        cnt += 1
        if cnt >= 8:
            break
    parity_rows = []
    for kind, name, crop in rows:
        summary, _ = m74.run_roi_u8_stage74(manifest, crop, mode="fixed", x32_mode="avg2",
                                            k01_policy="manifest9", b64_rounding="minus", warp_round="floor")
        x_t = st.st.warp_roi_corner_u8_torch(torch.from_numpy(crop.astype(np.uint8))).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x_t, return_details=True)
        parity_rows.append({
            "kind": kind, "sample": name,
            "p_raw_max_abs_diff": float(torch.max(torch.abs(out["p_raw"][0].cpu() - torch.tensor(np.rint(summary["head"]["0x00..0x07"]), dtype=torch.float64))).item()),
            "p3_raw_max_abs_diff": float(torch.max(torch.abs(out["p3_raw"][0].cpu() - torch.tensor(np.rint(summary["head"]["0x18..0x1b"]), dtype=torch.float64))).item()),
            "angle_raw_max_abs_diff": float(torch.max(torch.abs(out["angle_raw"][0].cpu() - torch.tensor(np.rint(summary["head"]["0x24"] + summary["head"]["0x28"] + summary["head"]["0x2c"]), dtype=torch.float64))).item()),
            "score_exact_diff": float(out["score_hard"][0].cpu().item() - summary["score_exact"]),
            "acc29_diff": int(round(out["score_acc29"][0].cpu().item()) - int(summary["acc29"])),
            "hidden100_max_abs_diff": float(torch.max(torch.abs(out["hidden100"][0].cpu() - torch.tensor(summary["hidden100"], dtype=torch.float64))).item()),
        })
    return {
        "candidate_weights_dir": str(weights_dir),
        "note": "candidate parity is PC-PyTorch vs frozen Stage74 PC reference using candidate weights, not hardware accuracy",
        "rows_checked": len(parity_rows),
        "max_p_raw_abs_diff": max(r["p_raw_max_abs_diff"] for r in parity_rows),
        "max_p3_raw_abs_diff": max(r["p3_raw_max_abs_diff"] for r in parity_rows),
        "max_angle_raw_abs_diff": max(r["angle_raw_max_abs_diff"] for r in parity_rows),
        "max_score_exact_abs_diff": max(abs(r["score_exact_diff"]) for r in parity_rows),
        "max_acc29_abs_diff": max(abs(r["acc29_diff"]) for r in parity_rows),
        "max_hidden100_abs_diff": max(r["hidden100_max_abs_diff"] for r in parity_rows),
        "rows": parity_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, default=R3 / "work" / "bird_eye_stage74_r3_weights")
    ap.add_argument("--tag", default="bird_eye_stage74_r3")
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--out-dir", type=Path, default=R3 / "reports")
    ap.add_argument("--train-run-dir", type=Path, default=None)
    ap.add_argument("--skip-r1", action="store_true")
    args = ap.parse_args()
    out_prefix = args.out_prefix or args.tag
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} weights_dir={args.weights_dir} out_prefix={out_prefix}", flush=True)

    annot = bd.load_cub_annotations()
    val_groups = bd.load_cub_groups(CUB / "dataset" / "cub_eye_val_all.csv", annot)
    val_rows = bd.load_manifest_rows(CUB / "dataset" / "cub_eye_val_all.csv")
    local_rows = bd.load_manifest_rows(LOCAL / "local_all56.csv")
    neg_val = bd.load_neg_rows([LOCAL / "neg_val.csv"])
    neg_hard_val = bd.load_neg_rows([R3 / "dataset" / "cub_hard_neg_val.csv"])
    paths = ([g["image"] for g in val_groups] + [r["image"] for r in local_rows] +
             [r["image"] for r in neg_val] + [r["image"] for r in neg_hard_val])
    cache_eval = load_cache(R1 / "work" / "gray_cache_eval.pkl", paths)
    bundle = ev.prepare_bundle(cache_eval)
    print("bundle counts", json.dumps(bundle["counts"], ensure_ascii=False), flush=True)

    # Candidate
    r2_model = st.build_model(args.weights_dir, trainable_mode="n6_18", device=device, zero_angles=False).eval()
    r2_metrics = ev.evaluate_bundle(r2_model, bundle, device)
    metrics_path = out_dir / f"final_eval_metrics_{out_prefix}.json"
    metrics_path.write_text(json.dumps(r2_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("candidate eval done", flush=True)

    # R1 reference on the same bundle (anatomical convention = R1's own convention)
    r1_metrics = None
    if R1_WEIGHTS_DIR.exists() and not args.skip_r1:
        r1_model = st.build_model(R1_WEIGHTS_DIR, trainable_mode="n6_18", device=device, zero_angles=False).eval()
        r1_metrics = ev.evaluate_bundle(r1_model, bundle, device)
        (out_dir / f"final_eval_metrics_r1_reference_{out_prefix}.json").write_text(
            json.dumps(r1_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print("R1 eval done", flush=True)
    r1_pub = {
        "cub_val_designated": {"mean_grid_px": 3.817, "median_grid_px": 2.801, "p90_grid_px": 8.089, "hit@3_grid_px": 0.531, "hit@5_grid_px": 0.741},
        "cam_val_designated": None,
        "local56_best_eye": {"mean_grid_px": 4.368, "median_grid_px": 3.642, "hit@3_grid_px": 0.446, "hit@5_grid_px": 0.607},
        "neg_official_frac_gt_0.9": 0.040, "neg_hard_frac_gt_0.9": 0.040,
        "note": "from R1 report (anatomical mapping); R1 re-evaluation (if run) is in final_eval_metrics_r1_reference_<prefix>.json",
    }

    # per-row predictions
    val_pred = predict_rows(r2_model, val_rows, cache_eval, annot, device)
    local_pred = predict_rows(r2_model, local_rows, cache_eval, annot, device)
    for name, rows in ((f"{args.tag}_cub_val_predictions.csv", val_pred), (f"{args.tag}_local56_predictions.csv", local_pred)):
        p = R3 / "candidates" / name
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # parity
    parity = candidate_parity(args.weights_dir, device, cache_eval)
    (out_dir / f"candidate_parity_{out_prefix}.json").write_text(json.dumps(parity, ensure_ascii=False, indent=2), encoding="utf-8")
    print("parity:", json.dumps({k: parity[k] for k in ("rows_checked", "max_p_raw_abs_diff", "max_p3_raw_abs_diff", "max_angle_raw_abs_diff", "max_score_exact_abs_diff", "max_acc29_abs_diff", "max_hidden100_abs_diff")}, ensure_ascii=False), flush=True)

    # figure: good/bad CUB val, cam-val good/bad, local56 good/bad, negs
    tiles = []
    val_sorted = sorted(val_pred, key=lambda x: x["screen_designated_grid_px"])
    for vp in [val_sorted[0], val_sorted[-1]]:
        bgr = cv2.imread(vp["image"], cv2.IMREAD_COLOR)
        box = {"x0": vp["x0"], "y0": vp["y0"], "side": vp["side"]}
        p1 = raw_to_src(vp["p1_grid_offset"], box); p2 = raw_to_src(vp["p2_grid_offset"], box)
        pts = [{"x": p1[0], "y": p1[1], "color": (0, 255, 0), "label": "P1"},
               {"x": p2[0], "y": p2[1], "color": (0, 200, 255), "label": "P2"},
               {"x": vp["eye_x"], "y": vp["eye_y"], "color": (0, 0, 255), "cross": True, "label": "GT"}]
        tiles.append(draw_example(bgr, box, pts, f"CUB val {vp['eye_label']} err={vp['screen_designated_grid_px']:.2f} sc={vp['score']:.2f}"))
    # camera-aligned CUB val good/bad
    cam_out = ev.run_x64_batches(r2_model, bundle["camval_x"], device, batch_size=512)
    cm = bundle["camval_meta"]
    cam_scores = []
    for i, m in enumerate(cm):
        if m["mode"] == "single":
            tx, ty = m["single_eye_raw"][0] / 256.0, m["single_eye_raw"][1] / 256.0
            p = cam_out["p_raw"][i, 0:2] / 256.0 if m["screen_single_role"] == "P1" else cam_out["p_raw"][i, 2:4] / 256.0
            e = math.hypot(p[0] - tx, p[1] - ty)
        else:
            t1 = np.array(m["target_p1"]) / 256.0; t2 = np.array(m["target_p2"]) / 256.0
            e1 = math.hypot(cam_out["p_raw"][i, 0] / 256.0 - t1[0], cam_out["p_raw"][i, 1] / 256.0 - t1[1])
            e2 = math.hypot(cam_out["p_raw"][i, 2] / 256.0 - t2[0], cam_out["p_raw"][i, 3] / 256.0 - t2[1])
            e = min(e1, e2)
        cam_scores.append((e, i))
    cam_scores.sort()
    for e, i in [cam_scores[0], cam_scores[-1]]:
        m = cm[i]
        bgr = cv2.imread(m["image"], cv2.IMREAD_COLOR)
        box = {"x0": m["x0"], "y0": m["y0"], "side": m["side"]}
        p1 = raw_to_src(cam_out["p_raw"][i, 0:2] / 256.0, box); p2 = raw_to_src(cam_out["p_raw"][i, 2:4] / 256.0, box)
        pts = [{"x": p1[0], "y": p1[1], "color": (0, 255, 0), "label": "P1"},
               {"x": p2[0], "y": p2[1], "color": (0, 200, 255), "label": "P2"}]
        for e_ in m["eyes"]:
            pts.append({"x": e_["x"], "y": e_["y"], "color": (0, 0, 255), "cross": True, "label": ""})
        tiles.append(draw_example(bgr, box, pts, f"CAM-ALIGNED {m['mode']} err={e:.2f} sc={cam_out['score'][i]:.2f}"))
    loc_sorted = sorted(local_pred, key=lambda x: x["best_grid_px"])
    for lp in [loc_sorted[0], loc_sorted[-1]]:
        bgr = cv2.imread(lp["image"], cv2.IMREAD_COLOR)
        box = {"x0": lp["x0"], "y0": lp["y0"], "side": lp["side"]}
        p1 = raw_to_src(lp["p1_grid_offset"], box); p2 = raw_to_src(lp["p2_grid_offset"], box)
        pts = [{"x": p1[0], "y": p1[1], "color": (0, 255, 0), "label": "P1"},
               {"x": p2[0], "y": p2[1], "color": (0, 200, 255), "label": "P2"},
               {"x": lp["eye_x"], "y": lp["eye_y"], "color": (0, 0, 255), "cross": True, "label": "GT"}]
        tiles.append(draw_example(bgr, box, pts, f"local56 best-eye err={lp['best_grid_px']:.2f} sc={lp['score']:.2f}"))
    # two neg tiles
    for rows_, arr_, title in ((neg_val, bundle["neg_val_x"], "official neg"), (neg_hard_val, bundle["hard_val_x"], "CUB hard neg")):
        outn = ev.run_x64_batches(r2_model, arr_[:1], device)
        r = rows_[0]; bgr = cv2.imread(r["image"], cv2.IMREAD_COLOR)
        box = {"x0": float(r["x0"]), "y0": float(r["y0"]), "side": float(r["side"])}
        tiles.append(draw_example(bgr, box, [], f"{title} sc={outn['score'][0]:.3f}"))
    while len(tiles) < 8:
        tiles.append(np.zeros((282, 256, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
    fig_path = fig_dir / f"r3_examples_{out_prefix}.png"
    cv2.imwrite(str(fig_path), sheet)
    print(f"wrote {fig_path}", flush=True)

    sm_r2 = ev.summarize_metrics(r2_metrics)
    sm_r1 = ev.summarize_metrics(r1_metrics) if r1_metrics else None
    def brief(rec):
        if rec is None: return None
        return {k: rec.get(k) for k in ("mean_grid_px", "median_grid_px", "p90_grid_px", "p95_grid_px", "hit@3_grid_px", "hit@5_grid_px", "mean_abs_px", "mean_roi_norm")}
    summary = {
        "tag": args.tag,
        "weights_dir": str(args.weights_dir),
        "metrics_file": str(metrics_path),
        "candidate": {
            "cub_val_designated_screen": brief(sm_r2["cub_val"]),
            "cub_val_anatomical_diagnostic": brief(sm_r2["cub_val_anat"]),
            "cub_val_best_eye": brief(sm_r2["cub_val_best_eye"]),
            "cub_val_score": sm_r2["cub_val_score"],
            "cam_val_designated_screen": brief(sm_r2["cam_val"]),
            "cam_val_anatomical_diagnostic": brief(sm_r2["cam_val_anat"]),
            "cam_val_best_eye": brief(sm_r2["cam_val_best_eye"]),
            "cam_val_single": brief(sm_r2["cam_val_single"]),
            "cam_val_pair": brief(sm_r2["cam_val_pair"]),
            "cam_val_score": sm_r2["cam_val_score"],
            "cub_pair": brief(sm_r2["cub_pair_val_eyes"]),
            "local56_best_eye": brief(sm_r2["local56_best_eye"]),
            "local56_score": sm_r2["local56_score"],
            "neg_official": sm_r2["neg_official"],
            "neg_hard": sm_r2["neg_hard"],
            "neg_camera_sample": sm_r2["neg_camera"],
        },
        "r1_reference": None if sm_r1 is None else {
            "cub_val_designated_anatomical": brief(sm_r1["cub_val_anat"]),
            "cub_val_designated_screen_diagnostic": brief(sm_r1["cub_val"]),
            "cub_val_best_eye": brief(sm_r1["cub_val_best_eye"]),
            "cam_val_designated_anatomical": brief(sm_r1["cam_val_anat"]),
            "cam_val_designated_screen_diagnostic": brief(sm_r1["cam_val"]),
            "cam_val_best_eye": brief(sm_r1["cam_val_best_eye"]),
            "local56_best_eye": brief(sm_r1["local56_best_eye"]),
            "neg_official": sm_r1["neg_official"],
            "neg_hard": sm_r1["neg_hard"],
            "neg_camera_sample": sm_r1["neg_camera"],
        },
        "r1_published": r1_pub,
        "parity": {k: parity[k] for k in ("rows_checked", "max_p_raw_abs_diff", "max_p3_raw_abs_diff", "max_angle_raw_abs_diff", "max_score_exact_abs_diff", "max_acc29_abs_diff", "max_hidden100_abs_diff")},
        "head_convention": "P1=screen-left, P2=screen-right; R1 used anatomical left/right. Both designated metrics measure the visible eye's designated head under each model's own convention.",
    }
    (out_dir / f"final_eval_summary_{out_prefix}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"candidate_cub": summary["candidate"]["cub_val_designated_screen"],
                      "candidate_camval": summary["candidate"]["cam_val_designated_screen"],
                      "r1_cub": summary["r1_reference"]["cub_val_designated_anatomical"] if sm_r1 else None,
                      "r1_camval": summary["r1_reference"]["cam_val_designated_anatomical"] if sm_r1 else None}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
