#!/usr/bin/env python3
"""Render contact sheets for existing camera-domain candidates (offline inspection)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
sys.path.insert(0, str(R2 / "scripts"))
import r2_data as bd  # noqa: E402


def label_tile(img_u8: np.ndarray, lines: list[str], size: int = 160) -> np.ndarray:
    if img_u8.ndim == 2:
        img_u8 = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    tile = cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_NEAREST)
    bar = np.zeros((38, size, 3), dtype=np.uint8)
    for i, line in enumerate(lines[:2]):
        cv2.putText(bar, line[:34], (2, 14 + i * 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([bar, tile])


def sheet(tiles: list[np.ndarray], cols: int = 6) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    out = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    return out


def main() -> int:
    fig_dir = R3 / "work" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    # 1) Aux full frames
    aux_frames = json.loads((R2 / "dataset" / "camera_aux_frames.json").read_text(encoding="utf-8"))
    tiles = []
    for f in aux_frames:
        im = cv2.imread(f["path"], cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        h, w = im.shape
        scale = 320.0 / max(h, w)
        im2 = cv2.resize(im, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_NEAREST)
        tile = np.zeros((225, 320, 3), dtype=np.uint8)
        tile[:im2.shape[0], :im2.shape[1]] = cv2.cvtColor(im2, cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, f["name"][:42], (2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(tile, f"{w}x{h}", (2, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(str(fig_dir / "r3_aux_frames.png"), sheet(tiles, cols=4))

    # 2) Top R2 aux candidate crops
    aux_rows = list(csv.DictReader((R2 / "reports" / "camera_aux_scores.csv").open(encoding="utf-8-sig")))
    aux_rows.sort(key=lambda r: float(r["score_r2"]), reverse=True)
    frames = {f["name"]: cv2.imread(f["path"], cv2.IMREAD_GRAYSCALE) for f in aux_frames}
    tiles = []
    for r in aux_rows[:24]:
        im = frames[r["frame"]]
        h, w = im.shape
        side = int(r["side"])
        left = int(r["cx"]) - side // 2
        top = int(r["cy"]) - side // 2
        gx = np.clip(np.arange(left, left + side), 0, w - 1)
        gy = np.clip(np.arange(top, top + side), 0, h - 1)
        crop = im[np.ix_(gy, gx)]
        tiles.append(label_tile(crop, [f"{float(r['score_r2']):.3f} {r['frame'][:16]}",
                                       f"({r['cx']},{r['cy']},{r['side']}) {r['kind'][:10]}"]))
    cv2.imwrite(str(fig_dir / "r3_top_aux_candidates.png"), sheet(tiles, cols=6))

    # 3) Top R2 main candidate crops
    main_rows = list(csv.DictReader((R2 / "reports" / "camera_candidate_scores.csv").open(encoding="utf-8-sig")))
    main_rows.sort(key=lambda r: float(r["score_r2"]), reverse=True)
    cf = bd.CameraFrames()
    tiles = []
    for r in main_rows[:24]:
        try:
            crop = cf.crop(r["sample"], float(r["cx"]), float(r["cy"]), int(r["side"]))
        except Exception:
            continue
        tiles.append(label_tile(crop, [f"{float(r['score_r2']):.3f} {r['sample'][:16]}",
                                       f"({r['cx']},{r['cy']},{r['side']}) {r['kind'][:11]}"]))
    cv2.imwrite(str(fig_dir / "r3_top_main_candidates.png"), sheet(tiles, cols=6))
    print(f"wrote {fig_dir / 'r3_aux_frames.png'}")
    print(f"wrote {fig_dir / 'r3_top_aux_candidates.png'}")
    print(f"wrote {fig_dir / 'r3_top_main_candidates.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
