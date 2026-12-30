#!/usr/bin/env python3
"""Calib4: stack extra copies of the top residual camera/aux/textUI negatives."""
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


def build(base_name: str, extra_name: str, top_name: str, top_n: int, extra_repeat: int, out_name: str):
    base, fields = read(DS / base_name)
    extra, _ = read(DS / extra_name)
    top, _ = read(DS / top_name)
    top = top[:top_n]
    extra_rows = [{k: r.get(k, "") for k in [x for x in fields if x in r or x in extra[0]]} for r in extra]
    # Use exactly the base fields for all rows.
    rows = [{k: r.get(k, "") for k in fields} for r in base]
    rows += [{k: r.get(k, "") for k in fields} for r in extra]
    rows += [{k: r.get(k, "") for k in fields} for _ in range(extra_repeat) for r in top]
    write(DS / out_name, rows, fields)
    return {"base": len(base), "medium_hard": len(extra), "top": len(top),
            "top_repeat": extra_repeat, "rows": len(rows), "output": str(DS / out_name)}


def main() -> int:
    report = {
        "camera": build("camera_neg_train_r2b.csv", "camera_neg_train_r3_hard2.csv", "mined_r3_camera_top_clean.csv",
                        30, 30, "camera_neg_train_r3_hard3.csv"),
        "aux": build("camera_aux_neg_r2b.csv", "camera_aux_neg_r3_hard2.csv", "mined_r3_aux_top.csv",
                     30, 60, "camera_aux_neg_r3_hard3.csv"),
        "textui": build("textui_train.csv", "textui_train_r3_hard2.csv", "textui_train_r3_calib.csv",
                        30, 40, "textui_train_r3_hard3.csv"),
    }
    (R3 / "reports" / "calib4_pools.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
