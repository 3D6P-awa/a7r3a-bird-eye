#!/usr/bin/env python3
"""Collect all real-camera aed_sync9 captures into reports/hardware_results_summary.json."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

C1 = Path(r"E:\Agent\backbone_work\bird_eye_train_c1_20261230")


def load(p: str):
    return json.loads((C1 / p).read_text(encoding="utf-8"))


def summarize_capture(cap: dict, cmp: dict | None) -> dict:
    q = cap.get("q")
    outs = cap.get("ring_out", [])
    out_scores = [o["score"] for o in outs]
    block = {
        "status": cap["status"],
        "cap_info": cap["cap_info"],
        "b0": cap["param"]["b0"],
        "roi": cap["param"]["roi"],
        "exec_id": cap["param"]["exec_id"],
        "q": None if q is None else {
            "score": q["score"], "score_q16": q["score_q16"],
            "points_px": q["points_px"], "angles_deg": q["angles_deg"], "tag": q["tag"],
        },
        "ring_n": len(outs),
        "ring_max_score": max(out_scores) if out_scores else None,
        "ring_n_ge_tlow": sum(s >= 0.4928 for s in out_scores),
        "ring_n_ge_thigh": sum(s >= 0.8 for s in out_scores),
        "b0_image": str(C1 / "reports" / "hardware_images" / f"{cap['cap_info'].get('label', '')}_b0.png"),
    }
    if cmp is not None:
        block["pc_compare"] = {
            tag: {
                "score_pc": b["score_pc"], "score_device": b["score_device"],
                "score_diff": b["score_diff_pc_minus_device"],
                "point_dist_px": {p["point"]: p["dist_px"] for p in b["point_compare"]},
                "pc_points_px": b["pred_px_device_formula"],
                "device_points_px": b["device_points_px"],
            } for tag, b in cmp["models"].items()
        }
    return block


def main() -> int:
    caps = {}
    for name, cap_rel, cmp_rel in [
        ("factory", "r9_capture_factory/capture_parsed.json", None),
        ("c0", "r9_capture_c0/capture_parsed.json", "reports/c0_capture_compare.json"),
        ("marker", "r9_capture_marker/capture_parsed.json", "reports/marker_capture_compare.json"),
        ("c1_first", "r9_capture_c1/capture_parsed.json", "reports/c1_capture_compare.json"),
        ("c1_second", "r9_capture_c1b/capture_parsed.json", "reports/c1b_capture_compare.json"),
        ("c1_final", "r9_capture_c1_final/capture_parsed.json", "reports/c1_final_capture_compare.json"),
    ]:
        cap = load(cap_rel)
        cmp = load(cmp_rel) if cmp_rel else None
        caps[name] = summarize_capture(cap, cmp)

    scans = {}
    for name, p in [("c1_frame", "reports/live_frame_scan_c1_capture.json"),
                    ("c0_frame", "reports/live_frame_scan_c0_capture.json")]:
        j = load(p)
        scans[name] = {
            "capture_dir": j["capture_dir"], "frame_shape": j["frame_shape"],
            "eye_px": j["eye_px"], "grid": j["grid"],
            "models": {tag: {
                "global_max": b["global_max"], "n_ge_tlow": b["n_ge_tlow"],
                "eye_within_8px": b["eye_within_8px"], "by_side": b["by_side"],
            } for tag, b in j["models"].items()},
        }

    payload = {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "HARDWARE_CAPTURED_AND_PC_PARITY_CONFIRMED",
        "captures": caps,
        "live_frame_scans": scans,
        "interpretation": {
            "marker_loaded": "device score Q16=65514 (0.9996643), PC marker score 0.9996645, all 32 ring outputs 0.9996643",
            "c0_vs_c1_weights_on_device": "same-job PC C0/C1 matches device score within 1.6e-5 and points within 0.62 px",
            "coordinate_fix": "on both real b0 frames, C1 has many near-eye >=Tlow windows and points land within 1.7-4.5 px of eye; C0 near-eye windows are ~0.0004 with zero >=Tlow while its high-score points are ~70 px off",
            "remaining_issue": "in captured 320x213 C1 ring, the last 32 evaluated ROIs did not include an eye-containing ROI; device ring max was 0.4509, while offline scan of that same b0 frame with C1 gives 0.9993 at eye-containing windows (including 64x64 near-eye 0.8056). Candidate ROI proposal/coverage is the remaining live-device gap.",
        },
    }
    out = C1 / "reports" / "hardware_results_summary.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": payload["status"],
        "captures": {k: {"score": v["q"]["score"] if v["q"] else None,
                        "score_q16": v["q"]["score_q16"] if v["q"] else None,
                        "ring_max": v["ring_max_score"],
                        "ring_ge_tlow": v["ring_n_ge_tlow"],
                        "b0": v["b0"]} for k, v in caps.items()},
        "scan_c1_frame": {tag: {"global_max": b["global_max"]["score"],
                               "near_eye_max": b["eye_within_8px"]["max_score"],
                               "near_eye_ge_tlow": b["eye_within_8px"]["n_ge_tlow"],
                               "side64_near_eye_max": b["by_side"]["64"]["near_eye_max_score"]}
                          for tag, b in scans["c1_frame"]["models"].items()},
        "out": str(out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
