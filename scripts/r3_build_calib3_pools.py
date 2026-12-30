#!/usr/bin/env python3
"""Build stronger hard-negative emphasis pools for score/N6 calibration3."""
from __future__ import annotations

import csv
import json
from pathlib import Path

R3 = Path(r"E:\Agent\backbone_work\bird_eye_train_r4_20261230")
DS = R3 / "dataset"


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), list(rd.fieldnames or [])


def write(path: Path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def build(base_name: str, mined_name: str, repeat: int, out_name: str, top_n: int | None = None):
    base, fields = read(DS / base_name)
    mined, _ = read(DS / mined_name)
    if top_n:
        mined = mined[:top_n]
    dup = [{k: r.get(k, "") for k in fields} for _ in range(repeat) for r in mined]
    rows = base + dup
    write(DS / out_name, rows, fields)
    return {"base": len(base), "top": len(mined), "repeat": repeat, "rows": len(rows), "output": str(DS / out_name)}


def main() -> int:
    report = {
        "camera": build("camera_neg_train_r2b.csv", "mined_r3_camera_top_clean.csv", 5, "camera_neg_train_r3_hard2.csv", 700),
        "aux": build("camera_aux_neg_r2b.csv", "mined_r3_aux_top.csv", 8, "camera_aux_neg_r3_hard2.csv", 600),
        "textui": build("textui_train.csv", "textui_train_r3_calib.csv", 4, "textui_train_r3_hard2.csv", 600),
    }
    (R3 / "reports" / "calib3_pools.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
