#!/usr/bin/env python3
"""Collect C1 PC-side evidence into reports/c1_summary.json."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(r"E:\Agent")
C1 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load(rel: str):
    return json.loads((C1 / rel).read_text(encoding="utf-8"))


def main() -> int:
    selftest = load("reports/c1_coord_selftest.json")
    sd = load("reports/same_domain_val_c1.json")
    sd_bin = load("reports/same_domain_val_c1_bin.json")
    c1_metrics = load("runs/c1_full/metrics_ep12.json")
    cam = load("reports/camera_stream_metrics_c1.json")
    marker = load("candidates/bird_eye_stage74_c1_marker_manifest.json")
    marker_eval = load("reports/c1_marker_eval.json")
    c1_manifest = load("candidates/bird_eye_stage74_c1_full_ep12_manifest.json")
    c0_manifest = load("candidates/bird_eye_stage74_r4b_ep02_manifest.json")
    c1_bin = C1 / "candidates" / "bird_eye_stage74_c1_full_ep12.bin"
    marker_bin = C1 / "candidates" / "bird_eye_stage74_c1_marker.bin"
    orig = ROOT / "a7r3a-research" / "n15_extracted" / "sabin" / "sa_aed.bin"

    hw_path = C1 / "reports" / "hardware_results_summary.json"
    hardware_block = {
        "camera_connected": False,
        "note": "No Sony VID_054C / ILCE device was present; experiments A/B and live experiment C are prepared but not executed.",
    }
    if hw_path.exists():
        hw = json.loads(hw_path.read_text(encoding="utf-8"))
        hardware_block = {
            "camera_connected": True,
            "status": hw.get("status"),
            "summary_file": str(hw_path),
            "note": hw.get("interpretation", {}).get("remaining_issue"),
        }
    summary = {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "PC + real-camera RAM-only A/B/C tests; no Flash writes",
        "coordinate_selftest": {
            "checks": selftest["checks"],
            "models": selftest["models"],
        },
        "same_domain_val": {
            "n_images": sd["n_images"],
            "C0_raw_device_formula_half_window_shifted": selftest["models"]["C0_raw_under_device_formula_should_be_half_window_off"]["points"],
            "C0_shift_plus8192_historical_parity": selftest["models"]["C0_shifted_plus8192_matches_historical_self_consistent_metrics"]["points"],
            "C1_full_ep12_ckpt": sd["models"]["C1_full_ep12"],
            "C1_full_ep12_bin": sd_bin["models"]["C1_bin"],
            "C1_headonly_ep06_diagnostic": sd["models"]["C1_headonly_ep06"],
        },
        "C1_CUB_CAM_ep12": {
            "cub_designated": c1_metrics["cub_val"]["designated_head"],
            "cam_designated": c1_metrics["cam_val"]["designated_head"],
            "local56_best_eye": c1_metrics["local56"]["best_eye_primary"],
            "neg_official_frac_gt_0.9": c1_metrics["negatives"]["official_neg_val"]["frac_gt_0.9"],
            "neg_hard_frac_gt_0.9": c1_metrics["negatives"]["cub_hard_neg_val"]["frac_gt_0.9"],
        },
        "camera_stream_pc": {},
        "marker": {
            "bin": str(marker_bin), "md5": md5_file(marker_bin), "sha256": sha256_file(marker_bin),
            "op29_zero": True, "op30_bias": [32767, 0, 0, 0],
            "pc_score_min": marker_eval["score_min"], "pc_score_max": marker_eval["score_max"],
            "pc_eval_n": marker_eval["n"],
        },
        "candidates": {
            "C0": {"bin": c0_manifest["bin"], "md5": md5_file(Path(c0_manifest["bin"])),
                   "sha256": sha256_file(Path(c0_manifest["bin"])),
                   "status": c0_manifest.get("status")},
            "C1": {"bin": str(c1_bin), "md5": md5_file(c1_bin), "sha256": sha256_file(c1_bin),
                   "status": c1_manifest.get("status")},
        },
        "integrity": {
            "original_bin": str(orig), "md5": md5_file(orig), "sha256": sha256_file(orig),
        },
        "hardware": hardware_block,
    }
    for tag in ("C0_bin", "C1_bin", "factory"):
        summary["camera_stream_pc"][tag] = {
            "all_13": cam["main"]["all_13"][tag],
            "aux_full_frame": cam["main"]["aux_full_frame"][tag],
            "native_selected_rois": {
                k: cam["main"]["native_selected_rois"][tag].get(k) for k in ("n", "min", "max", "mean", "count_ge_tlow")
            },
            "textui_val": cam["textui_val"][tag],
            "textui_real_stress": cam["textui_real_stress"][tag],
        }
    out = C1 / "reports" / "c1_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "OK", "out": str(out),
                      "C0_md5": summary["candidates"]["C0"]["md5"],
                      "C1_md5": summary["candidates"]["C1"]["md5"],
                      "marker_md5": summary["marker"]["md5"],
                      "original_md5": summary["integrity"]["md5"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
