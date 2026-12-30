#!/usr/bin/env python3
"""Rank R3 checkpoints using CUB no-harm gate + runtime-threshold candidate streams."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(r"E:\Agent")
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
SCRIPTS = R3 / "scripts"
sys.path.insert(0, str(SCRIPTS))
import r3_eval as ev  # noqa: E402

R2_REF = {"mean_grid_px": 3.083, "median_grid_px": 2.339, "hit@3_grid_px": 0.6243, "hit@5_grid_px": 0.8356,
          "cam_mean_grid_px": 3.747, "cam_median_grid_px": 2.744, "cam_hit@3_grid_px": 0.543, "cam_hit@5_grid_px": 0.760}


def cam_summary(metrics: dict, tag: str) -> dict:
    m = metrics["main"]
    def block(sub, key="candidate"):
        return m.get(sub, {}).get(tag, {}).get(key, {})
    def frame(sub):
        return m.get(sub, {}).get(tag, {}).get("frame", {})
    aux_m = metrics.get("main", {}).get("aux_full_frame", {})
    aux_c = aux_m.get(tag, {}).get("candidate", {})
    aux_f = aux_m.get(tag, {}).get("frame", {})
    tv = metrics.get("textui_val", {})
    tv_c = tv.get(tag, {}) if isinstance(tv, dict) else {}
    trs = metrics.get("textui_real_stress", {})
    trs_c = trs.get(tag, {}) if isinstance(trs, dict) else {}
    return {
        "main_ge_tlow": block("all_13").get("count_ge_tlow"),
        "main_ge_thigh": block("all_13").get("count_ge_thigh"),
        "main_max": block("all_13").get("max"),
        "main_frames_ge_tlow": frame("all_13").get("frames_ge_tlow"),
        "main_frames_ge_thigh": frame("all_13").get("frames_ge_thigh"),
        "val_ge_tlow": block("val_3_heldout").get("count_ge_tlow"),
        "val_ge_thigh": block("val_3_heldout").get("count_ge_thigh"),
        "val_max": block("val_3_heldout").get("max"),
        "val_frames_ge_tlow": frame("val_3_heldout").get("frames_ge_tlow"),
        "val_frames_ge_thigh": frame("val_3_heldout").get("frames_ge_thigh"),
        "train_ge_tlow": block("train_10").get("count_ge_tlow"),
        "train_ge_thigh": block("train_10").get("count_ge_thigh"),
        "aux_ge_tlow": aux_c.get("count_ge_tlow"),
        "aux_ge_thigh": aux_c.get("count_ge_thigh"),
        "aux_max": aux_c.get("max"),
        "aux_frames_ge_tlow": aux_f.get("frames_ge_tlow"),
        "aux_frames_ge_thigh": aux_f.get("frames_ge_thigh"),
        "textui_val_ge_tlow": tv_c.get("count_ge_tlow"),
        "textui_val_ge_thigh": tv_c.get("count_ge_thigh"),
        "textui_val_max": tv_c.get("max"),
        "textui_real_ge_tlow": trs_c.get("count_ge_tlow"),
        "textui_real_ge_thigh": trs_c.get("count_ge_thigh"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-json", type=Path, default=R3 / "reports" / "camera_stream_metrics_all.json")
    ap.add_argument("--out-json", type=Path, default=R3 / "reports" / "model_selection.json")
    ap.add_argument("--require-noharm", action="store_true", default=False)
    args = ap.parse_args()
    cam = json.loads(args.camera_json.read_text(encoding="utf-8"))
    thresholds = cam.get("thresholds", {"tlow": 0.4928, "thigh": 0.8})
    candidates = []
    for tag, meta in cam.get("models", {}).items():
        if meta.get("kind") != "checkpoint":
            continue
        run_dir = Path(meta["path"]).parent
        epoch = int(meta.get("epoch") or -1)
        mp = run_dir / f"metrics_ep{epoch:02d}.json"
        if not mp.exists():
            continue
        raw = json.loads(mp.read_text(encoding="utf-8"))
        sm = ev.summarize_metrics(raw)
        cv = sm["cub_val"]; cvm = sm["cam_val"]; loc = sm["local56_best_eye"]
        no, nh = sm["neg_official"], sm["neg_hard"]
        noharm = (cv["mean_grid_px"] <= R2_REF["mean_grid_px"] and cv["median_grid_px"] <= R2_REF["median_grid_px"]
                  and cv["hit@3_grid_px"] >= R2_REF["hit@3_grid_px"] and cv["hit@5_grid_px"] >= R2_REF["hit@5_grid_px"])
        cs = cam_summary(cam, tag)
        th_count = sum(v for v in (cs["main_ge_thigh"], cs["val_ge_thigh"], cs["aux_ge_thigh"]) if v is not None)
        tlow_count = sum(v for v in (cs["main_ge_tlow"], cs["val_ge_tlow"], cs["aux_ge_tlow"]) if v is not None)
        txt_th = cs["textui_val_ge_thigh"] if cs["textui_val_ge_thigh"] is not None else 10**9
        txt_tlow = cs["textui_val_ge_tlow"] if cs["textui_val_ge_tlow"] is not None else 10**9
        rec = {
            "tag": tag, "run_dir": str(run_dir), "epoch": epoch, "mode": meta.get("mode"),
            "cub_val": {k: cv.get(k) for k in ("mean_grid_px", "median_grid_px", "p90_grid_px",
                                                "hit@3_grid_px", "hit@5_grid_px")},
            "cam_val": {k: cvm.get(k) for k in ("mean_grid_px", "median_grid_px", "p90_grid_px",
                                                 "hit@3_grid_px", "hit@5_grid_px")},
            "local56": {k: loc.get(k) for k in ("mean_grid_px", "median_grid_px", "hit@3_grid_px", "hit@5_grid_px")},
            "neg_official_frac_gt_0.9": no.get("frac_gt_0.9"),
            "neg_hard_frac_gt_0.9": nh.get("frac_gt_0.9"),
            "noharm_vs_r2_cub": bool(noharm),
            "camera": cs,
            "stream_high_total": th_count, "stream_tlow_total": tlow_count,
        }
        # Selection key: CUB no-harm gate first; then all runtime-threshold false triggers;
        # then text/UI; then geometric fidelity.
        rec["selection_key"] = [
            0 if noharm else 1,
            th_count, tlow_count, txt_th, txt_tlow,
            cs.get("aux_max") if cs.get("aux_max") is not None else 1e9,
            cs.get("main_max") if cs.get("main_max") is not None else 1e9,
            cv["mean_grid_px"], cvm["mean_grid_px"], loc["mean_grid_px"],
            0 if meta.get("mode") == "all_n0n6" else 1,  # tie-break preference only
        ]
        candidates.append(rec)
    candidates.sort(key=lambda r: r["selection_key"])
    eligible = [c for c in candidates if c["noharm_vs_r2_cub"]]
    pool = eligible if (args.require_noharm and eligible) else candidates
    selected = pool[0] if pool else None
    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "camera_json": str(args.camera_json), "thresholds": thresholds,
        "reference_r2": R2_REF,
        "selection_rule": "lexicographic: CUB no-harm vs R2 -> total >=Thigh on main13/val3/aux -> total >=Tlow -> textui_val >=Thigh/>=Tlow -> aux max -> main max -> CUB/cam_val/local geometry -> all_n0n6 tie-break",
        "eligible_noharm_count": len(eligible),
        "selected": selected,
        "ranking": candidates,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if selected:
        print(json.dumps({"selected": selected["tag"], "epoch": selected["epoch"], "mode": selected["mode"],
                          "noharm": selected["noharm_vs_r2_cub"], "cub": selected["cub_val"],
                          "stream": selected["camera"]}, ensure_ascii=False, indent=2))
    else:
        print("no checkpoint candidates found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
