#!/usr/bin/env python3
"""Load same-domain A7R3A annotation manifests as Stage74/CUB-compatible groups."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _num(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    return float(s)


def manifest_rows_to_groups(rows: list[dict]) -> list[dict]:
    """Convert one-row-per-image annotation manifest into positive groups.

    Human-confirmed P1/P2 roles are carried explicitly (`role` field), so
    `screen_eye_roles` never silently swaps them. P3 is optional and remains a
    weak beak/nose hypothesis.
    """
    by_img: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_img[str(Path(r["image"]))].append(r)
    groups = []
    for img, rr in sorted(by_img.items()):
        r = rr[0]
        W, H = int(float(r["width"])), int(float(r["height"]))
        eyes = []
        for role, prefix in (("P1", "p1"), ("P2", "p2")):
            x = _num(r.get(f"{prefix}_x")); y = _num(r.get(f"{prefix}_y"))
            if x is not None and y is not None:
                eyes.append({"label": role.lower(), "role": role, "x": float(x), "y": float(y)})
        if not eyes:
            raise ValueError(f"{img}: no P1/P2 eye coordinates")
        eyes.sort(key=lambda e: 0 if e["role"] == "P1" else 1)
        bx = _num(r.get("p3_x")); by = _num(r.get("p3_y"))
        beak = (float(bx), float(by)) if (bx is not None and by is not None) else None
        if len(eyes) == 2:
            iod = math.hypot(eyes[0]["x"] - eyes[1]["x"], eyes[0]["y"] - eyes[1]["y"])
            base_side = max(48.0, 3.1 * iod)
        else:
            e = eyes[0]
            if beak is not None:
                proxy = float(np.clip(1.78 * math.hypot(e["x"] - beak[0], e["y"] - beak[1]), 25.0, 150.0))
            else:
                proxy = 60.0
            base_side = max(64.0, 3.1 * proxy)
        groups.append({
            "image": img, "width": W, "height": H, "eyes": eyes, "beak": beak,
            "base_side": float(base_side),
            "mode": "pair" if len(eyes) == 2 else "single",
            "source_group": r.get("source_group", ""),
            "label_quality": r.get("label_quality", ""),
            "reviewer": r.get("reviewer", ""),
            "notes": r.get("notes", ""),
        })
    return groups


def load_same_domain_groups(manifest_csv: Path) -> list[dict]:
    p = Path(manifest_csv)
    if not p.exists():
        return []
    rows = [r for r in read_csv(p) if str(r.get("image", "")).strip()]
    return manifest_rows_to_groups(rows)


__all__ = ["read_csv", "manifest_rows_to_groups", "load_same_domain_groups"]
