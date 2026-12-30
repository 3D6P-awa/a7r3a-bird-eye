#!/usr/bin/env python3
"""Build hard-focused calibration pools by repeating miner top rows (no val leakage)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(r"E:\Agent")
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
DS = R3 / "dataset"


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), list(rd.fieldnames or [])


def write(path: Path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main() -> int:
    report = {}
    for label, base_name, mined_name, rep, out_name, key_fields in (
        ("camera", "camera_neg_train_r2b.csv", "mined_r3_camera_top_clean.csv", 3,
         "camera_neg_train_r3_hard.csv", ["sample", "cx", "cy", "side"]),
        ("aux", "camera_aux_neg_r2b.csv", "mined_r3_aux_top.csv", 3,
         "camera_aux_neg_r3_hard.csv", ["frame", "cx", "cy", "side"]),
        ("textui", "textui_train.csv", "textui_train_r3_calib.csv", 2,
         "textui_train_r3_hard.csv", ["image", "x0", "y0", "side"]),
    ):
        base, base_fields = read(DS / base_name)
        mined, mined_fields = read(DS / mined_name)
        # Keep intersection fields and repeat miner top rows to raise their sampling rate.
        fields = list(base_fields)
        dup = []
        for _ in range(rep):
            for r in mined:
                dup.append({k: r.get(k, "") for k in fields})
        rows = base + dup
        write(DS / out_name, rows, fields)
        report[label] = {"base": len(base), "miner_top": len(mined), "repeat": rep,
                         "output": str(DS / out_name), "rows": len(rows)}
    (R3 / "reports" / "calib2_pools.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
