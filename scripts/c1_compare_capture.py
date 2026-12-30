#!/usr/bin/env python3
"""Compare a same-job aed_sync9 capture with PC C0/C1/marker predictions.

Input is the parsed capture directory produced by r9_parse_capture.py.
PC reconstruction: edge-replicate ROI from full b0 Y -> hardware corner
bilinear resize to 64x64 -> Stage74 int16 model. Points are reported in b0 px.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

# Repo-local layout: repo root is the C1 working directory.
C1 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C1 / "scripts"))
import stage74_torch as st  # noqa: E402
from c1_layers import forward_layers  # noqa: E402
from r3_camera_eval import load_model_from_spec  # noqa: E402


def model_specs() -> dict[str, str]:
    return {
        "C0_r4b_ep02": "ckpt:" + str(C1 / "baseline_r4b_calib" / "params_ep02.pt"),
        "C1_full_ep12": str(C1 / "work" / "bird_eye_stage74_c1_full_ep12_weights"),
        "C1_marker": str(C1 / "work" / "bird_eye_stage74_c1_marker_weights"),
        "factory": "original",
    }


def point_px(raw_xy: np.ndarray, roi: dict, channel: str) -> np.ndarray:
    side = roi["rw"] if channel == "x" else roi["rh"]
    tl = roi["top_left_x"] if channel == "x" else roi["top_left_y"]
    return tl + (raw_xy / 16384.0) * side


def layer_stats(t: torch.Tensor) -> dict:
    a = t.detach().to(torch.float64).cpu().numpy()
    return {"shape": list(a.shape), "min": float(a.min()), "max": float(a.max()),
            "mean": float(a.mean()), "sum": float(a.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-dir", type=Path, default=C1 / "r9_capture")
    ap.add_argument("--tag", default="capture")
    args = ap.parse_args()
    cap = json.loads((args.capture_dir / "capture_parsed.json").read_text(encoding="utf-8"))
    if cap.get("status") != "OK":
        raise SystemExit(f"capture not complete: {cap.get('status')}")
    roi_info = cap["param"]["roi"]
    device_q = cap["q"]
    roi_y = np.load(args.capture_dir / "roi_Y.npy")
    # Hardware corner-bilinear ROI -> 64x64 (same as stage74_torch reference).
    # warp_roi_corner returns [1,64,64] float64 codes; model wants [B,1,64,64].
    x64 = st.warp_roi_corner_u8_torch(torch.from_numpy(np.ascontiguousarray(roi_y)), out_h=64, out_w=64, gain=128)
    if x64.dim() == 2:
        x64 = x64.unsqueeze(0)
    x64 = x64.unsqueeze(0)
    np.save(args.capture_dir / f"x64_{args.tag}.npy", x64[0, 0].cpu().numpy())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "tag": args.tag,
        "capture": cap["cap_info"],
        "param": cap["param"],
        "device_q": device_q,
        "pc_input": {"roi_y_shape": list(roi_y.shape), "x64_shape": list(x64.shape)},
        "models": {},
    }
    specs = model_specs()
    if not st.WEIGHTS_DIR.exists():
        # Factory weight dir is not shipped here. C0 (a checkpoint on top of the
        # factory weights) also needs it to build the model structure, so skip
        # both and still compare C1/marker weights directories.
        specs.pop("factory", None)
        specs.pop("C0_r4b_ep02", None)
    for tag, spec in specs.items():
        model, meta = load_model_from_spec(spec, device)
        model.eval()
        with torch.no_grad():
            out = model(x64.to(device), return_details=True)
        p_raw = out["p_raw"][0].detach().cpu().numpy().astype(np.float64)
        score = float(out["score_hard"][0].detach().cpu())
        # Raw i16 code -> absolute b0 pixel using the device formula.
        pred_px = [
            float(point_px(p_raw[0], roi_info, "x")), float(point_px(p_raw[1], roi_info, "y")),
            float(point_px(p_raw[2], roi_info, "x")), float(point_px(p_raw[3], roi_info, "y")),
            float(point_px(out["p3_raw"][0, 0].detach().cpu().item(), roi_info, "x")),
            float(point_px(out["p3_raw"][0, 1].detach().cpu().item(), roi_info, "y")),
        ]
        dev_pts = device_q["points_px"]
        per_pt = []
        for j in range(3):
            dx = pred_px[2 * j] - dev_pts[2 * j]
            dy = pred_px[2 * j + 1] - dev_pts[2 * j + 1]
            per_pt.append({"point": f"P{j+1}", "pc_px": pred_px[2 * j:2 * j + 2],
                           "device_px": dev_pts[2 * j:2 * j + 2], "dx_px": dx, "dy_px": dy,
                           "dist_px": math.hypot(dx, dy)})
        block = {
            "model": meta, "p_raw": [float(v) for v in p_raw],
            "p3_raw": [float(v) for v in out["p3_raw"][0].detach().cpu().numpy()],
            "pred_px_device_formula": pred_px,
            "device_points_px": dev_pts,
            "point_compare": per_pt,
            "score_pc": score,
            "score_device": device_q["score"],
            "score_diff_pc_minus_device": score - device_q["score"],
            "angles_pc_raw": [float(v) for v in out["angle_raw"][0].detach().cpu().numpy()],
        }
        if tag in ("C1_full_ep12", "C0_r4b_ep02"):
            layers = forward_layers(model, x64.to(device))
            block["layer_stats"] = {k: layer_stats(v) for k, v in layers.items()}
            npz = {k: v.detach().cpu().numpy() for k, v in layers.items()}
            np.savez_compressed(args.capture_dir / f"layers_{tag}_{args.tag}.npz", **npz)
        report["models"][tag] = block

    out_path = args.capture_dir / f"capture_compare_{args.tag}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "tag": args.tag, "capture_state": cap["cap_info"],
        "models": {t: {
            "score_pc": b["score_pc"], "score_device": b["score_device"],
            "score_diff": b["score_diff_pc_minus_device"],
            "point_dist_px": {p["point"]: p["dist_px"] for p in b["point_compare"]},
            "pc_points_px": b["pred_px_device_formula"],
            "device_points_px": b["device_points_px"],
        } for t, b in report["models"].items()},
        "out": str(out_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
