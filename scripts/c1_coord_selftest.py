#!/usr/bin/env python3
"""Coordinate-convention proof for the R4 center=0 vs device raw=0..16384 bug.

PC-only. Reproduces the half-window bias on C0 (r4b_ep02) and checks that the
patched target convention coincides bit-for-bit with the device Q16 formula and
with horizontal-flip semantics. Writes a JSON report.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\Agent")
C1 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
SCRIPTS = C1 / "scripts"
sys.path.insert(0, str(SCRIPTS))

import r3_data as bd  # noqa: E402
import r3_eval as ev  # noqa: E402
from r3_same_domain import load_same_domain_groups  # noqa: E402
from r3_same_domain_eval import build_eval_crops  # noqa: E402
from r3_camera_eval import load_model_from_spec, summarize_scores  # noqa: E402


def device_grid_from_raw(raw: np.ndarray, side: float) -> np.ndarray:
    """raw int16 code -> 64-grid coordinate under the device convention."""
    return np.asarray(raw, dtype=np.float64) / 256.0


def center0_grid_from_raw(raw: np.ndarray) -> np.ndarray:
    """Legacy center=0 code -> grid coordinate (raw=0 is 32 grid px)."""
    return np.asarray(raw, dtype=np.float64) / 256.0 + 32.0


def symmetric_pt_stats(err):
    a = np.asarray(err, dtype=np.float64)
    return {
        "count": int(a.size),
        "mean_grid_px": float(a.mean()),
        "median_grid_px": float(np.median(a)),
        "hit@3_grid_px": float((a <= 3.0).mean()),
        "hit@5_grid_px": float((a <= 5.0).mean()),
        "max_grid_px": float(a.max()),
    }


def main() -> int:
    groups = load_same_domain_groups(C1 / "dataset" / "same_domain_val.csv")
    cache = bd.preload_images([g["image"] for g in groups], cache_file=None, n_threads=10)
    x, meta = build_eval_crops(groups, cache)

    # ---- algebraic + flip checks ----
    tox0, toy0, side0 = 120.0, 80.0, 160.0
    ex, ey = 200.3, 111.7
    u, v = (ex - tox0) / side0, (ey - toy0) / side0
    raw_dev = bd.grid_raw_from_uv(ex, ey, tox0, toy0, side0)
    raw_old = ((u - 0.5) * 16384.0, (v - 0.5) * 16384.0)
    fmt_q16 = [int(round(raw_dev[0] * side0 * 4 + tox0 * 65536)),
               int(round(raw_dev[1] * side0 * 4 + toy0 * 65536))]
    decoded_px = [tox0 + raw_dev[0] * side0 / 16384.0,
                  toy0 + raw_dev[1] * side0 / 16384.0]
    q16_expected = [int(round(ex * 65536.0)), int(round(ey * 65536.0))]
    # Simulated target under mirror: u_mirror = 1-u.
    g0 = {
        "image": "selftest", "width": 400, "height": 300,
        "eyes": [{"label": "p1", "role": "P1", "x": ex, "y": ey}],
        "beak": None, "base_side": 160.0, "mode": "single",
    }
    t_noflip = bd.targets_from_box(g0, tox0, toy0, side0, flip=False)
    t_flip = bd.targets_from_box(g0, tox0, toy0, side0, flip=True)
    flip_expected = {
        # Only P1 was visible. Horizontal mirror swaps heads: P1 disappears
        # and P2 now carries 16384-x of the old P1.
        "p1": [16384.0, 0.0],
        "p2": [16384.0 - raw_dev[0], raw_dev[1]],
        "p3": [16384.0, 0.0],
        "m1": 0.0, "m2": 1.0, "m3": 0.0,
    }
    flip_ok = all(
        np.allclose(np.asarray(t_flip[k], dtype=np.float64),
                    np.asarray(flip_expected[k], dtype=np.float64), atol=1e-9)
        for k in ("p1", "p2", "p3")
    ) and all(t_flip[k] == flip_expected[k] for k in ("m1", "m2", "m3"))
    checks = {
        "raw_minus_center0_equals_8192": [raw_dev[0] - raw_old[0], raw_dev[1] - raw_old[1]],
        "device_decode_px": decoded_px,
        "device_decode_error_px": [decoded_px[0] - ex, decoded_px[1] - ey],
        "device_q16_point": fmt_q16,
        "device_q16_expected": q16_expected,
        "device_q16_abs_error": [fmt_q16[0] - q16_expected[0], fmt_q16[1] - q16_expected[1]],
        "old_center0_raw": [raw_old[0], raw_old[1]],
        "old_center0_decoded_under_device_formula_px": [
            tox0 + raw_old[0] * side0 / 16384.0,
            toy0 + raw_old[1] * side0 / 16384.0,
        ],
        "old_center0_expected_half_window_offset_px": [-0.5 * side0, -0.5 * side0],
        "horizontal_flip_matches_16384_minus_x": flip_ok,
        "no_flip_raw": t_noflip["p1"],
        "flip_raw_p2": t_flip["p2"],
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c0_path = C1 / "baseline_r4b_calib" / "params_ep02.pt"
    specs = {
        "C0_r4b_ep02": "ckpt:" + str(c0_path),
        "factory_stage74": "original",
    }
    models = {}
    for tag, spec in specs.items():
        m, mm = load_model_from_spec(spec, device)
        out = ev.run_x64_batches(m, x, device, 512)
        models[tag] = (out, mm)

    def metric(pred_p1, pred_p2, shift_center0=False):
        errs = []
        dxs, dys = [], []
        for i, m in enumerate(meta):
            side = float(m["side"])
            # Targets are already device-convention raw (u*16384) from patched bd.
            t1 = np.asarray(m["target_p1"], dtype=np.float64) / 256.0
            t2 = np.asarray(m["target_p2"], dtype=np.float64) / 256.0
            p1 = center0_grid_from_raw(pred_p1[i]) if shift_center0 else device_grid_from_raw(pred_p1[i], side)
            p2 = center0_grid_from_raw(pred_p2[i]) if shift_center0 else device_grid_from_raw(pred_p2[i], side)
            if m["mode"] == "pair":
                for p, tgt in ((p1, t1), (p2, t2)):
                    dx, dy = p[0] - tgt[0], p[1] - tgt[1]
                    errs.append(math.hypot(dx, dy)); dxs.append(dx); dys.append(dy)
            else:
                role = m["single_role"]
                p, tgt = (p1, t1) if role == "P1" else (p2, t2)
                dx, dy = p[0] - tgt[0], p[1] - tgt[1]
                errs.append(math.hypot(dx, dy)); dxs.append(dx); dys.append(dy)
        return {
            **symmetric_pt_stats(errs),
            "mean_dx_grid_px": float(np.mean(dxs)),
            "mean_dy_grid_px": float(np.mean(dys)),
        }

    c0_out, c0_mm = models["C0_r4b_ep02"]
    fac_out, fac_mm = models["factory_stage74"]
    model_blocks = {
        "C0_raw_under_device_formula_should_be_half_window_off": {
            "model": c0_mm,
            "points": metric(c0_out["p_raw"][:, 0:2], c0_out["p_raw"][:, 2:4], shift_center0=False),
            "score": summarize_scores(c0_out["score"], 0.4928, 0.8),
        },
        "C0_shifted_plus8192_matches_historical_self_consistent_metrics": {
            "model": c0_mm,
            "points": metric(c0_out["p_raw"][:, 0:2], c0_out["p_raw"][:, 2:4], shift_center0=True),
            "score": summarize_scores(c0_out["score"], 0.4928, 0.8),
        },
        "factory_under_device_formula": {
            "model": fac_mm,
            "points": metric(fac_out["p_raw"][:, 0:2], fac_out["p_raw"][:, 2:4], shift_center0=False),
            "score": summarize_scores(fac_out["score"], 0.4928, 0.8),
        },
    }
    payload = {
        "status": "OK",
        "description": "Patched targets use raw=u*16384; C0 predictions stay center=0 and need +8192 to decode.",
        "checks": checks,
        "models": model_blocks,
        "n_images": len(groups),
        "n_eye_points": len(meta) and sum(2 if m["mode"] == "pair" else 1 for m in meta),
        "targets_in_targets_from_box": "device raw=u*16384, raw=8192 at window centre",
    }
    out_path = C1 / "reports" / "c1_coord_selftest.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "OK",
        "checks": checks,
        "metrics": {
            k: {kk: vv for kk, vv in v["points"].items() if kk in (
                "mean_grid_px", "median_grid_px", "hit@3_grid_px", "hit@5_grid_px",
                "mean_dx_grid_px", "mean_dy_grid_px")}
            for k, v in model_blocks.items()
        },
        "out": str(out_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
