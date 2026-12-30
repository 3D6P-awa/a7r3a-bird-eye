#!/usr/bin/env python3
"""Synthetic-only selftest: annotation JSON -> manifest -> same-domain group -> dataset sample."""
from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"E:\Agent")
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
SCRIPTS = R3 / "scripts"
sys.path.insert(0, str(SCRIPTS))
import r3_annotations as ann  # noqa: E402
from r3_data import R3TrainDataset  # noqa: E402
from r3_same_domain import load_same_domain_groups  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="r3_pipeline_selftest_") as td_s:
        td = Path(td_s)
        img = td / "dummy_pair.jpg"
        Image.fromarray((np.random.default_rng(1).normal(128, 30, (600, 800)).clip(0, 255)).astype("uint8")).save(img)
        data = {
            "schema": "a7r3a_bird_annotation_r3_v1",
            "images": [{"name": img.name, "path": str(img), "width": 800, "height": 600}],
            "annotations": {img.name: {
                "image": str(img), "width": 800, "height": 600, "eyeCount": "2",
                "reviewer": "synthetic_selftest", "pts": [{"x": 300, "y": 220}, {"x": 430, "y": 224}, {"x": 365, "y": 320}],
            }},
        }
        jp = td / "annot.json"; jp.write_text(json.dumps(data), encoding="utf-8")
        rows, _ = ann.load_annotations([jp])
        conv = ann.split_and_write(rows, td / "out", val_fraction=0.0)
        groups = load_same_domain_groups(Path(conv["train_csv"]))
        assert len(groups) == 1 and groups[0]["mode"] == "pair" and groups[0]["beak"] is not None
        cache = {str(img): np.asarray(Image.open(img).convert("L"))}
        ds = R3TrainDataset([], [], [], cache, same_domain_groups=groups, same_domain_prob=1.0, pair_repeat=2)
        assert len(ds) == 2
        s = ds[0]
        assert float(s["is_pos"]) == 1.0 and float(s["m1"]) == 1.0 and float(s["m2"]) == 1.0 and float(s["m3"]) == 1.0
        assert s["x64"].shape == (1, 64, 64) and float(s["p1"][0]) < float(s["p2"][0])
        # Role swap under flip preserves P1(screen-left) < P2(screen-right) in
        # raw coordinates; check repeated draws stay valid and finite.
        for i in range(6):
            si = ds[i % len(ds)]
            assert float(si["p1"][0]) < float(si["p2"][0])
            assert np.isfinite(si["x64"].numpy()).all()
    report = {"status": "SELFTEST_OK", "synthetic_only": True,
              "checked_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    (R3 / "reports" / "pipeline_selftest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
