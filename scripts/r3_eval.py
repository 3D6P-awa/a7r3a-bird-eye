#!/usr/bin/env python3
"""R2 evaluation bundle: official CUB val, camera-ROI-aligned CUB val, pair val,
local56, and negative score sets.

Main designated-head convention: screen-left->P1, screen-right->P2 for R2.
R1's anatomical convention is evaluated as a diagnostic (`designated_anatomical`)
so R1/R2 localization capability on camera-aligned CUB crops can be compared.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import r3_data as bd

ROOT = Path(r"E:\Agent")
CUB = ROOT / "af-train-data" / "cub200_part"
LOCAL = ROOT / "af-train-data" / "native-aed-20261225" / "dataset"


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q)) if a.size else float("nan")


def error_stats(err_grid: np.ndarray, side_px: np.ndarray) -> dict:
    err_grid = np.asarray(err_grid, dtype=np.float64)
    side_px = np.asarray(side_px, dtype=np.float64)
    abs_px = err_grid * side_px / 64.0
    norm = err_grid / 64.0
    return {
        "count": int(err_grid.size),
        "mean_grid_px": float(err_grid.mean()) if err_grid.size else None,
        "median_grid_px": _pct(err_grid, 50),
        "p90_grid_px": _pct(err_grid, 90),
        "p95_grid_px": _pct(err_grid, 95),
        "max_grid_px": float(err_grid.max()) if err_grid.size else None,
        "hit@3_grid_px": float((err_grid <= 3.0).mean()) if err_grid.size else None,
        "hit@5_grid_px": float((err_grid <= 5.0).mean()) if err_grid.size else None,
        "mean_abs_px": float(abs_px.mean()) if abs_px.size else None,
        "median_abs_px": _pct(abs_px, 50),
        "p90_abs_px": _pct(abs_px, 90),
        "hit@3_abs_px": float((abs_px <= 3.0).mean()) if abs_px.size else None,
        "hit@5_abs_px": float((abs_px <= 5.0).mean()) if abs_px.size else None,
        "mean_roi_norm": float(norm.mean()) if norm.size else None,
        "median_roi_norm": _pct(norm, 50),
        "p90_roi_norm": _pct(norm, 90),
    }


def _roc_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    pos = np.asarray(pos, dtype=np.float64); neg = np.asarray(neg, dtype=np.float64)
    if not pos.size or not neg.size:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size, dtype=np.float64)
    sorted_vals = allv[order]
    i = 0
    while i < allv.size:
        j = i
        while j + 1 < allv.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = pos.size; n_neg = neg.size
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def score_stats(score: np.ndarray) -> dict:
    score = np.asarray(score, dtype=np.float64)
    if not score.size:
        return {"count": 0}
    return {
        "count": int(score.size),
        "mean": float(score.mean()), "median": _pct(score, 50),
        "p10": _pct(score, 10), "p90": _pct(score, 90), "p95": _pct(score, 95),
        "min": float(score.min()), "max": float(score.max()),
        "frac_gt_0.5": float((score > 0.5).mean()),
        "frac_gt_0.6": float((score >= 0.6).mean()),
        "frac_gt_0.9": float((score > 0.9).mean()),
        "frac_gt_0.98": float((score >= 0.98).mean()),
        "frac_gt_0.99": float((score > 0.99).mean()),
    }


def manifest_head_assignments(rows: list[dict], annot: dict) -> dict[str, dict]:
    """Assign screen-order and anatomical heads for each manifest row."""
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["image"]].append(r)
    out = {}
    for img, rr in by_img.items():
        if len(rr) >= 2:
            a, b = rr[0], rr[1]
            if float(a["eye_x_px"]) < float(b["eye_x_px"]):
                left, right = a, b
            elif float(b["eye_x_px"]) < float(a["eye_x_px"]):
                left, right = b, a
            else:
                left = a if a["eye_label"] == "right_eye" else b
                right = b if left is a else a
            screen_roles = {id(left): "P1", id(right): "P2"}
            src = "pair_x_order"
        else:
            r = rr[0]
            beak = bd._beak_for_image(annot, img)
            ex = float(r["eye_x_px"])
            if beak is not None and abs(beak[0] - ex) > 1e-6:
                screen_roles = {id(r): ("P1" if ex < beak[0] else "P2")}
                src = "single_beak_side"
            else:
                screen_roles = {id(r): ("P1" if r["eye_label"] == "right_eye" else "P2")}
                src = "single_anatomical_prior"
        for r in rr:
            out[(img, r["eye_label"], round(float(r["eye_x_px"]), 3))] = {
                "designated_head": screen_roles[id(r)],
                "anatomical_head": "P1" if r["eye_label"] == "left_eye" else "P2",
                "head_rule": src,
            }
    return out


def build_crops_for_manifest(rows: list[dict], cache: dict[str, np.ndarray], annot: dict | None = None) -> tuple[np.ndarray, list[dict]]:
    if annot is None:
        annot = bd.load_cub_annotations()
    assigns = manifest_head_assignments(rows, annot)
    xs = []
    meta = []
    for r in rows:
        gray = cache[r["image"]]
        x64 = bd.warp_source_crop_x64(gray, r["_x0"], r["_y0"], r["_side"], augment=False)
        xs.append(x64)
        ex, ey = float(r["eye_x_px"]), float(r["eye_y_px"])
        tx, ty = bd.grid_raw_from_uv(ex, ey, r["_x0"], r["_y0"], r["_side"])
        key = (r["image"], r["eye_label"], round(ex, 3))
        asn = assigns[key]
        meta.append({
            "image": r["image"], "eye_label": r.get("eye_label", ""),
            "target_raw": [tx, ty], "eye_x": ex, "eye_y": ey,
            "x0": r["_x0"], "y0": r["_y0"], "side": r["_side"],
            "width": r["_W"], "height": r["_H"],
            "label_quality": r.get("label_quality", ""),
            "designated_head": asn["designated_head"],
            "anatomical_head": asn["anatomical_head"],
            "head_rule": asn["head_rule"],
        })
    return np.stack(xs, axis=0), meta


def build_pair_crops(groups: list[dict], cache: dict[str, np.ndarray]) -> tuple[np.ndarray, list[dict]]:
    xs = []; meta = []
    for g in groups:
        if g["mode"] != "pair":
            continue
        eyes = g["eyes"]
        if float(eyes[0]["x"]) <= float(eyes[1]["x"]):
            left, right = eyes[0], eyes[1]
        else:
            left, right = eyes[1], eyes[0]
        iod = math.hypot(left["x"] - right["x"], left["y"] - right["y"])
        side = max(g["base_side"], iod * 1.65 + 48.0, 112.0)
        midx = (left["x"] + right["x"]) / 2.0
        midy = (left["y"] + right["y"]) / 2.0
        x0 = midx - side / 2.0
        y0 = midy - side / 2.0
        gray = cache[g["image"]]
        x64 = bd.warp_source_crop_x64(gray, x0, y0, side, augment=False)
        xs.append(x64)
        p1 = list(bd.grid_raw_from_uv(left["x"], left["y"], x0, y0, side))
        p2 = list(bd.grid_raw_from_uv(right["x"], right["y"], x0, y0, side))
        p3 = [0.0, 0.0]; m3 = 0.0
        if g["beak"] is not None:
            bx, by = g["beak"]
            u = (bx - x0) / side; v = (by - y0) / side
            if 0.02 <= u <= 0.98 and 0.02 <= v <= 0.98:
                p3 = list(bd.grid_raw_from_uv(bx, by, x0, y0, side))
                m3 = 1.0
        meta.append({
            "image": g["image"], "target_p1": p1, "target_p2": p2,
            "target_p3": p3, "m3": m3, "iod_px": iod, "side": side,
            "x0": x0, "y0": y0,
            "left_eye": {"x": left["x"], "y": left["y"], "label": left["label"]},
            "right_eye": {"x": right["x"], "y": right["y"], "label": right["label"]},
            "beak": g["beak"],
            "role_source": "P1=screen-left(x), P2=screen-right(x)",
        })
    return np.stack(xs, axis=0), meta


def build_camera_val_crops(groups: list[dict], cache: dict[str, np.ndarray], seed: int = 20261230) -> tuple[np.ndarray, list[dict]]:
    """One deterministic camera-aligned crop per CUB val image (single/pair).

    Pair images yield two eye points; single images yield one -> 5,867 eye points.
    """
    xs = []; meta = []
    for gi, g in enumerate(groups):
        rng = np.random.default_rng(seed * 1000003 + gi * 9176 + 11)
        box = None
        tgt = None
        # Ensure the fixed camera-aligned val crop actually contains every
        # visible pair eye (tail offsets can otherwise push one eye OOB).
        for _attempt in range(50):
            box = bd.sample_positive_box(g, rng, camera_prob=1.0)
            tgt = bd.targets_from_box(g, box["x0"], box["y0"], box["side"], flip=False)
            if g["mode"] != "pair" or (tgt["m1"] > 0.5 and tgt["m2"] > 0.5):
                break
        assert box is not None and tgt is not None
        x0, y0, side = box["x0"], box["y0"], box["side"]
        gray = cache[g["image"]]
        x64 = bd.warp_source_crop_x64(gray, x0, y0, side, augment=False, flip=False)
        xs.append(x64)
        roles = bd.screen_eye_roles(g)
        eye_single = (roles.get("P1") or roles.get("P2")) if g["mode"] == "single" else None
        single_role = "P1" if ("P1" in roles and g["mode"] == "single") else ("P2" if g["mode"] == "single" else None)
        anatomical_single = None
        if eye_single is not None:
            anatomical_single = "P1" if eye_single["label"] == "left_eye" else "P2"
            bex, bey = eye_single["x"], eye_single["y"]
            single_raw = list(bd.grid_raw_from_uv(bex, bey, x0, y0, side))
        else:
            single_raw = None
        meta.append({
            "image": g["image"], "mode": g["mode"], "width": g["width"], "height": g["height"],
            "x0": x0, "y0": y0, "side": side, "proxy_iod": box["proxy_iod"],
            "ratio_side_over_iod": box["ratio_side_over_iod"], "box_tag": box["tag"],
            "target_p1": tgt["p1"], "target_p2": tgt["p2"], "target_p3": tgt["p3"],
            "m1": tgt["m1"], "m2": tgt["m2"], "m3": tgt["m3"],
            "screen_single_role": single_role,
            "anatomical_single_role": anatomical_single,
            "single_eye_raw": single_raw,
            "single_eye_label": eye_single["label"] if eye_single else None,
            "eyes": g["eyes"], "beak": g["beak"],
        })
    return np.stack(xs, axis=0), meta


def build_neg_crops(rows: list[dict], cache: dict[str, np.ndarray]) -> np.ndarray:
    xs = []
    for r in rows:
        gray = cache[r["image"]]
        xs.append(bd.warp_source_crop_x64(gray, float(r["x0"]), float(r["y0"]), float(r["side"]), augment=False))
    return np.stack(xs, axis=0)


def run_x64_batches(model, x_np: np.ndarray, device, batch_size: int = 256) -> dict:
    outputs = {"p_raw": [], "p3_raw": [], "score": [], "angle_raw": []}
    if len(x_np) == 0:
        return {k: np.zeros((0, 0)) for k in outputs}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[i:i + batch_size]).unsqueeze(1).to(device)
            out = model(xb)
            outputs["p_raw"].append(out["p_raw"].detach().cpu().numpy())
            outputs["p3_raw"].append(out["p3_raw"].detach().cpu().numpy())
            outputs["score"].append(out["score_hard"].detach().cpu().numpy())
            outputs["angle_raw"].append(out["angle_raw"].detach().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in outputs.items()}


def prepare_bundle(cache: dict[str, np.ndarray]) -> dict:
    annot = bd.load_cub_annotations()
    val_rows = bd.load_manifest_rows(CUB / "dataset" / "cub_eye_val_all.csv")
    val_x, val_meta = build_crops_for_manifest(val_rows, cache, annot)
    by_img = defaultdict(list)
    for m in val_meta:
        by_img[m["image"]].append(m)
    iod_by_img = {}
    for img, rr in by_img.items():
        if len(rr) == 2:
            a, b = rr
            iod_by_img[img] = math.hypot(a["eye_x"] - b["eye_x"], a["eye_y"] - b["eye_y"])
    val_groups = bd.load_cub_groups(CUB / "dataset" / "cub_eye_val_all.csv", annot)
    pair_groups = [g for g in val_groups if g["mode"] == "pair"]
    pair_x, pair_meta = build_pair_crops(pair_groups, cache)
    camval_x, camval_meta = build_camera_val_crops(val_groups, cache)
    local_rows = bd.load_manifest_rows(LOCAL / "local_all56.csv")
    local_x, local_meta = build_crops_for_manifest(local_rows, cache, annot)
    neg_val_rows = bd.load_neg_rows([LOCAL / "neg_val.csv"])
    neg_val_x = build_neg_crops(neg_val_rows, cache)
    hard_val_rows = bd.load_neg_rows([bd.DATASET_DIR / "cub_hard_neg_val.csv"])
    hard_val_x = build_neg_crops(hard_val_rows, cache)
    # Sampled camera-domain held-out negatives for per-epoch sanity.
    cam_rows = []
    cam_x = np.zeros((0, 64, 64), dtype=np.float32)
    cam_csv = bd.DATASET_DIR / "camera_neg_val.csv"
    if cam_csv.exists():
        cf = bd.CameraFrames()
        cam_rows = bd.read_csv(cam_csv)
        arrs = []
        for r in cam_rows:
            try:
                crop = cf.crop(r["sample"], float(r["cx"]), float(r["cy"]), int(r["side"]))
                arrs.append(bd.camera_crop_x64(crop, augment=False, rng=None, flip=False, aug_strength=1.0))
            except Exception:
                continue
        if arrs:
            cam_x = np.stack(arrs, axis=0)
    return {
        "val_x": val_x, "val_meta": val_meta, "val_iod_by_img": iod_by_img,
        "pair_x": pair_x, "pair_meta": pair_meta,
        "camval_x": camval_x, "camval_meta": camval_meta,
        "local_x": local_x, "local_meta": local_meta,
        "neg_val_x": neg_val_x, "hard_val_x": hard_val_x,
        "camera_neg_x": cam_x, "camera_neg_meta": cam_rows[:len(cam_x)],
        "counts": {
            "cub_val_rows": len(val_meta), "cub_val_images": len(by_img),
            "cub_val_pair_images": len(pair_meta),
            "camval_crops": len(camval_meta),
            "camval_eye_points": sum(1 if m["mode"] == "single" else int(round(m["m1"] + m["m2"])) for m in camval_meta),
            "local56_rows": len(local_meta),
            "neg_val_rows": len(neg_val_rows), "hard_neg_val_rows": len(hard_val_rows),
            "camera_neg_val_rows": len(cam_x),
        },
    }


def evaluate_bundle(model, bundle: dict, device, batch_size: int = 512) -> dict:
    # ---- CUB val manifest ----
    val_out = run_x64_batches(model, bundle["val_x"], device, batch_size)
    meta = bundle["val_meta"]
    N = len(meta)
    p1 = val_out["p_raw"][:, 0:2] / 256.0
    p2 = val_out["p_raw"][:, 2:4] / 256.0
    scores = val_out["score"]
    dx1 = np.zeros(N); dy1 = np.zeros(N); dx2 = np.zeros(N); dy2 = np.zeros(N)
    d_des = np.zeros(N); d_anat = np.zeros(N); dx_des = np.zeros(N); dy_des = np.zeros(N)
    side_arr = np.zeros(N); best_des = np.zeros(N); is_pair = np.zeros(N, dtype=bool)
    labels = []
    for i, m in enumerate(meta):
        tx, ty = m["target_raw"][0] / 256.0, m["target_raw"][1] / 256.0
        dx1[i], dy1[i] = p1[i, 0] - tx, p1[i, 1] - ty
        dx2[i], dy2[i] = p2[i, 0] - tx, p2[i, 1] - ty
        if m["designated_head"] == "P1":
            dx_des[i], dy_des[i] = dx1[i], dy1[i]
        else:
            dx_des[i], dy_des[i] = dx2[i], dy2[i]
        d_des[i] = math.hypot(dx_des[i], dy_des[i])
        if m["anatomical_head"] == "P1":
            d_anat[i] = math.hypot(dx1[i], dy1[i])
        else:
            d_anat[i] = math.hypot(dx2[i], dy2[i])
        e1 = math.hypot(dx1[i], dy1[i]); e2 = math.hypot(dx2[i], dy2[i])
        best_des[i] = min(e1, e2)
        side_arr[i] = m["side"]
        is_pair[i] = m["image"] in bundle["val_iod_by_img"]
        labels.append(m["eye_label"])
    iod_bins = [(0, 5), (5, 20), (20, 35), (35, 50), (50, 80), (80, 1e9)]
    iod_bin_stats = {}
    pair_rows = [i for i in range(N) if is_pair[i]]
    for lo, hi in iod_bins:
        idx = [i for i in pair_rows if lo <= bundle["val_iod_by_img"][meta[i]["image"]] < hi]
        if idx:
            iod_px = np.array([bundle["val_iod_by_img"][meta[i]["image"]] for i in idx])
            iod_bin_stats[f"{lo}-{hi if hi < 1e8 else 'inf'}px"] = {
                "n_eye_points": len(idx), "n_images": len(set(meta[i]["image"] for i in idx)),
                "iod_px_mean": float(iod_px.mean()), **error_stats(d_des[idx], side_arr[idx]),
            }
    side_bins = {}
    for lo, hi in [(0, 140), (140, 160), (160, 180), (180, 210), (210, 1e9)]:
        idx = [i for i in range(N) if (not is_pair[i]) and lo <= side_arr[i] < hi]
        if idx:
            side_bins[f"{lo}-{hi if hi < 1e8 else 'inf'}px"] = error_stats(d_des[idx], side_arr[idx])
    cub_val = {
        "designated_head": {
            **error_stats(d_des, side_arr),
            "mean_dx_grid_px": float(dx_des.mean()), "mean_dy_grid_px": float(dy_des.mean()),
            "x_mae_grid_px": float(np.mean(np.abs(dx_des))), "y_mae_grid_px": float(np.mean(np.abs(dy_des))),
        },
        "designated_anatomical_diagnostic": error_stats(d_anat, side_arr),
        "best_eye_diagnostic": error_stats(best_des, side_arr),
        "p1_head_all_eyes_diagnostic": error_stats(np.hypot(dx1, dy1), side_arr),
        "p2_head_all_eyes_diagnostic": error_stats(np.hypot(dx2, dy2), side_arr),
        "score_positive": score_stats(scores),
        "iod_bins_designated": iod_bin_stats,
        "single_eye_crop_side_bins_proxy": side_bins,
        "label_counts": {k: int(sum(1 for x in labels if x == k)) for k in sorted(set(labels))},
        "head_rule_counts": {k: int(sum(1 for m in meta if m["head_rule"] == k)) for k in sorted(set(m["head_rule"] for m in meta))},
    }
    # ---- CUB pair joint val (screen order) ----
    pair_out = run_x64_batches(model, bundle["pair_x"], device, batch_size) if len(bundle["pair_x"]) else None
    if pair_out is not None:
        P = len(bundle["pair_meta"])
        p1r = pair_out["p_raw"][:, 0:2] / 256.0
        p2r = pair_out["p_raw"][:, 2:4] / 256.0
        p3r = pair_out["p3_raw"] / 256.0
        e1 = []; e2 = []; e3 = []; eps = []; eps3 = []; iod_arr = []; pair_scores = pair_out["score"]
        for i, m in enumerate(bundle["pair_meta"]):
            t1 = np.array(m["target_p1"]) / 256.0; t2 = np.array(m["target_p2"]) / 256.0
            e1.append(math.hypot(p1r[i, 0] - t1[0], p1r[i, 1] - t1[1]))
            e2.append(math.hypot(p2r[i, 0] - t2[0], p2r[i, 1] - t2[1]))
            if m["m3"] > 0.5:
                t3 = np.array(m["target_p3"]) / 256.0
                e3.append(math.hypot(p3r[i, 0] - t3[0], p3r[i, 1] - t3[1])); eps3.append(m["side"])
            eps.append(m["side"]); iod_arr.append(m["iod_px"])
        e1 = np.array(e1); e2 = np.array(e2); e3 = np.array(e3); eps = np.array(eps); iod_arr = np.array(iod_arr)
        pair_iod_bins = {}
        for lo, hi in iod_bins:
            idx = np.where((iod_arr >= lo) & (iod_arr < hi))[0]
            if idx.size:
                pair_iod_bins[f"{lo}-{hi if hi < 1e8 else 'inf'}px"] = {
                    "n_images": int(idx.size),
                    **error_stats(np.concatenate([e1[idx], e2[idx]]), np.concatenate([eps[idx], eps[idx]])),
                }
        pair_val = {
            "count_images": P,
            "eye_both_heads": error_stats(np.concatenate([e1, e2]), np.concatenate([eps, eps])),
            "p1_screen_left": error_stats(e1, eps),
            "p2_screen_right": error_stats(e2, eps),
            "p3_beak_hypothesis": error_stats(e3, np.array(eps3)) if e3.size else {"count": 0},
            "p3_supervised_count": int(e3.size),
            "score_positive": score_stats(pair_scores),
            "iod_bins": pair_iod_bins,
            "role_source": "P1=screen-left(x), P2=screen-right(x)",
        }
    else:
        pair_val = {"count_images": 0}
    # ---- camera-ROI-aligned CUB val ----
    cam_out = run_x64_batches(model, bundle["camval_x"], device, batch_size)
    cm = bundle["camval_meta"]
    cp1 = cam_out["p_raw"][:, 0:2] / 256.0
    cp2 = cam_out["p_raw"][:, 2:4] / 256.0
    des_err = []; anat_err = []; best_err = []; des_side = []; anat_side = []; best_side = []
    single_err = []; pair_err = []; single_side = []; pair_side = []; single_anat_err = []
    ratios = []; tags = {}
    for i, m in enumerate(cm):
        side = m["side"]
        ratios.append(m["ratio_side_over_iod"])
        tags[m["box_tag"]] = tags.get(m["box_tag"], 0) + 1
        if m["mode"] == "single":
            tx, ty = m["single_eye_raw"][0] / 256.0, m["single_eye_raw"][1] / 256.0
            e1 = math.hypot(cp1[i, 0] - tx, cp1[i, 1] - ty)
            e2 = math.hypot(cp2[i, 0] - tx, cp2[i, 1] - ty)
            e_screen = e1 if m["screen_single_role"] == "P1" else e2
            e_anat = e1 if m["anatomical_single_role"] == "P1" else e2
            des_err.append(e_screen); des_side.append(side)
            anat_err.append(e_anat); anat_side.append(side)
            single_err.append(e_screen); single_side.append(side); single_anat_err.append(e_anat)
            best = min(e1, e2); best_err.append(best); best_side.append(side)
        else:
            if m["m1"] > 0.5:
                t1 = np.array(m["target_p1"]) / 256.0
                e1 = math.hypot(cp1[i, 0] - t1[0], cp1[i, 1] - t1[1])
                des_err.append(e1); des_side.append(side); anat_err.append(e1); anat_side.append(side)
                pair_err.append(e1); pair_side.append(side)
            if m["m2"] > 0.5:
                t2 = np.array(m["target_p2"]) / 256.0
                e2 = math.hypot(cp2[i, 0] - t2[0], cp2[i, 1] - t2[1])
                des_err.append(e2); des_side.append(side); anat_err.append(e2); anat_side.append(side)
                pair_err.append(e2); pair_side.append(side)
            best = min(math.hypot(cp1[i, 0] - np.array(m["target_p1"])[0] / 256.0, cp1[i, 1] - np.array(m["target_p1"])[1] / 256.0),
                       math.hypot(cp2[i, 0] - np.array(m["target_p2"])[0] / 256.0, cp2[i, 1] - np.array(m["target_p2"])[1] / 256.0)) if m["m1"] > 0.5 and m["m2"] > 0.5 else None
            if best is not None:
                best_err.append(best); best_side.append(side)
    cam_val = {
        "crop_count": len(cm),
        "designated_head": error_stats(np.array(des_err), np.array(des_side)),
        "designated_anatomical_diagnostic": error_stats(np.array(anat_err), np.array(anat_side)),
        "best_eye_diagnostic": error_stats(np.array(best_err), np.array(best_side)),
        "single_eye": error_stats(np.array(single_err), np.array(single_side)),
        "single_eye_anatomical_diagnostic": error_stats(np.array(single_anat_err), np.array(single_side)),
        "pair_eye_both_heads": error_stats(np.array(pair_err), np.array(pair_side)),
        "score_positive": score_stats(cam_out["score"]),
        "box_tag_counts": tags,
        "ratio_side_over_iod": {
            "count": len(ratios), "mean": float(np.mean(ratios)), "median": _pct(np.array(ratios), 50),
            "min": float(np.min(ratios)), "max": float(np.max(ratios)),
        },
    }
    # ---- local 56 external ----
    loc_out = run_x64_batches(model, bundle["local_x"], device, batch_size)
    lmeta = bundle["local_meta"]; L = len(lmeta)
    lp1 = loc_out["p_raw"][:, 0:2] / 256.0; lp2 = loc_out["p_raw"][:, 2:4] / 256.0
    lside = np.array([m["side"] for m in lmeta], dtype=np.float64)
    e1 = []; e2 = []
    for i, m in enumerate(lmeta):
        tx, ty = m["target_raw"][0] / 256.0, m["target_raw"][1] / 256.0
        e1.append(math.hypot(lp1[i, 0] - tx, lp1[i, 1] - ty)); e2.append(math.hypot(lp2[i, 0] - tx, lp2[i, 1] - ty))
    e1 = np.array(e1); e2 = np.array(e2); best = np.minimum(e1, e2)
    local = {
        "best_eye_primary": error_stats(best, lside),
        "p1_only": error_stats(e1, lside),
        "p2_only": error_stats(e2, lside),
        "by_side_bins": {
            f"{lo}-{hi if hi < 1e8 else 'inf'}px": error_stats(best[(lside >= lo) & (lside < hi)], lside[(lside >= lo) & (lside < hi)])
            for lo, hi in [(0, 140), (140, 180), (180, 210), (210, 1e9)]
            if np.any((lside >= lo) & (lside < hi))
        },
        "score_positive": score_stats(loc_out["score"]),
    }
    # ---- negatives val ----
    neg_out = run_x64_batches(model, bundle["neg_val_x"], device, batch_size)
    hard_out = run_x64_batches(model, bundle["hard_val_x"], device, batch_size)
    neg_scores = neg_out["score"]; hard_scores = hard_out["score"]
    neg_val = {
        "official_neg_val": {
            **score_stats(neg_scores),
            "auc_vs_cub_val_pos": _roc_auc(scores, neg_scores),
            "auc_vs_camval_pos": _roc_auc(cam_out["score"], neg_scores),
            "auc_vs_local56_pos": _roc_auc(loc_out["score"], neg_scores),
        },
        "cub_hard_neg_val": {
            **score_stats(hard_scores),
            "auc_vs_cub_val_pos": _roc_auc(scores, hard_scores),
            "auc_vs_camval_pos": _roc_auc(cam_out["score"], hard_scores),
            "auc_vs_local56_pos": _roc_auc(loc_out["score"], hard_scores),
        },
    }
    cam_neg_scores = run_x64_batches(model, bundle["camera_neg_x"], device, batch_size)["score"] if len(bundle["camera_neg_x"]) else np.zeros(0)
    neg_val["camera_domain_val_sample"] = {
        **score_stats(cam_neg_scores),
        "auc_vs_cub_val_pos": _roc_auc(scores, cam_neg_scores),
        "auc_vs_camval_pos": _roc_auc(cam_out["score"], cam_neg_scores),
    }
    return {
        "cub_val": cub_val,
        "cub_pair_val": pair_val,
        "cam_val": cam_val,
        "local56": local,
        "negatives": neg_val,
        "counts": bundle["counts"],
    }


def summarize_metrics(m: dict) -> dict:
    return {
        "cub_val": m["cub_val"]["designated_head"],
        "cub_val_anat": m["cub_val"]["designated_anatomical_diagnostic"],
        "cub_val_best_eye": m["cub_val"]["best_eye_diagnostic"],
        "cub_val_score": m["cub_val"]["score_positive"],
        "cam_val": m["cam_val"]["designated_head"],
        "cam_val_anat": m["cam_val"]["designated_anatomical_diagnostic"],
        "cam_val_best_eye": m["cam_val"]["best_eye_diagnostic"],
        "cam_val_single": m["cam_val"]["single_eye"],
        "cam_val_pair": m["cam_val"]["pair_eye_both_heads"],
        "cam_val_score": m["cam_val"]["score_positive"],
        "cub_pair_val_eyes": m["cub_pair_val"].get("eye_both_heads", {}),
        "local56_best_eye": m["local56"]["best_eye_primary"],
        "local56_score": m["local56"]["score_positive"],
        "neg_official": m["negatives"]["official_neg_val"],
        "neg_hard": m["negatives"]["cub_hard_neg_val"],
        "neg_camera": m["negatives"]["camera_domain_val_sample"],
    }


__all__ = [
    "prepare_bundle", "evaluate_bundle", "summarize_metrics", "error_stats", "score_stats",
    "run_x64_batches", "build_camera_val_crops", "build_crops_for_manifest", "build_pair_crops",
    "manifest_head_assignments",
]
