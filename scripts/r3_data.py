#!/usr/bin/env python3
"""R3 data pipeline: R2-compatible camera-ROI positives + text/UI hard negatives + same-domain hooks.

R3 keeps the R2 conventions:
  * screen-left -> P1, screen-right -> P2 (original 13 samples: P1.x<P2.x 13/13);
    single eye assigned by eye-vs-beak side (fallback anatomical prior when beak
    is not visible); horizontal flip swaps P1/P2 and masks.
  * positives mostly sampled with camera ROI prior: side ~ ratio*IOD (or
    eye-beak proxy for single eyes), ratio centered near 3.1, eye near center
    with mostly tight offsets; a minority keeps R1-style broad boxes so the
    official CUB val manifest crops are not forgotten.
  * negatives include camera-domain non-bird candidate crops, auxiliary
    full-frame previews, official/CUB-hard/synthetic negatives, and a new
    text/UI/screen hard-negative source (kind code 6).
  * same-domain A7R3A annotated groups can be mixed into positives when
    annotations are supplied; without annotations the hook is inert.
"""
from __future__ import annotations

import csv
import json
import math
import pickle
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(r"E:\Agent")
CUB = ROOT / "af-train-data" / "cub200_part"
LOCAL = ROOT / "af-train-data" / "native-aed-20261225" / "dataset"
R1 = ROOT / "backbone_work" / "bird_eye_train_20261229"
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
DATASET_DIR = R3 / "dataset"
WORK = R3 / "work"
CAMERA_DIR = ROOT / "backbone_work" / "a7r3a_v5"
CAMERA_HELDOUT = {
    "20261229_192711_good",
    "20261229_193443_good",
    "20261229_193944_good",
}


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def s32(v: int) -> int:
    v = int(v) & 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def load_cub_annotations() -> dict:
    annot = CUB / "annotations"
    parts = {}
    for line in (annot / "parts.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            pid, name = line.split(maxsplit=1)
            parts[int(pid)] = name.strip()
    image_ids = {}
    for line in (annot / "images.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            iid, rel = line.split(maxsplit=1)
            image_ids[str(CUB / "images" / rel.strip())] = int(iid)
    locs = defaultdict(dict)
    for line in (annot / "part_locs.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            iid, pid, x, y, vis = line.split()
            locs[int(iid)][int(pid)] = (float(x), float(y), int(vis))
    return {"parts": parts, "image_ids": image_ids, "locs": locs}


def _beak_for_image(annot: dict, img: str):
    iid = annot["image_ids"].get(str(img))
    if iid is None:
        return None
    b = annot["locs"][iid].get(2)
    if b is not None and b[2] == 1:
        return (float(b[0]), float(b[1]))
    return None


def load_cub_groups(csv_path: Path, annot: dict | None = None) -> list[dict]:
    """Group per-eye manifest rows into one item per image (single or pair)."""
    if annot is None:
        annot = load_cub_annotations()
    rows = read_csv(csv_path)
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["image"]].append(r)
    groups = []
    for img, rr in sorted(by_img.items()):
        img = str(Path(img))
        for r in rr:
            r["image"] = img
        W, H = int(rr[0]["width"]), int(rr[0]["height"])
        beak = _beak_for_image(annot, img)
        eyes = []
        for r in rr:
            eyes.append({
                "label": r["eye_label"],
                "x": float(r["eye_x_px"]),
                "y": float(r["eye_y_px"]),
            })
        if len(eyes) > 2:
            eyes = [e for e in eyes if e["label"] == "left_eye"][:1] + [e for e in eyes if e["label"] == "right_eye"][:1]
        groups.append({
            "image": img,
            "width": W,
            "height": H,
            "eyes": eyes,
            "beak": beak,
            "base_side": float(np.mean([float(r["crop_side_px"]) for r in rr])),
            "mode": "pair" if len(eyes) == 2 else "single",
        })
    return groups


def load_manifest_rows(csv_path: Path) -> list[dict]:
    rows = read_csv(csv_path)
    for r in rows:
        r["image"] = str(Path(r["image"]))
        W = int(r["width"])
        H = int(r["height"])
        side = int(round(float(r["crop_side_norm"]) * W))
        x0 = int(round(float(r["crop_x0_norm"]) * W))
        y0 = int(round(float(r["crop_y0_norm"]) * H))
        r["_W"] = W
        r["_H"] = H
        r["_x0"] = x0
        r["_y0"] = y0
        r["_side"] = side
    return rows


def load_neg_rows(paths: list[Path], dedupe: bool = True) -> list[dict]:
    rows = []
    seen = set()
    for p in paths:
        for r in read_csv(p):
            r["image"] = str(Path(r["image"]))
            key = (r["image"], r["x0"], r["y0"], r["side"])
            if dedupe and key in seen:
                continue
            seen.add(key)
            rows.append(r)
    return rows


def preload_images(paths: list[str], cache_file: Path | None = None, n_threads: int = 8) -> dict[str, np.ndarray]:
    paths = sorted(set(str(Path(p)) for p in paths))
    if cache_file is not None and Path(cache_file).exists():
        with Path(cache_file).open("rb") as f:
            cache = pickle.load(f)
        if all(p in cache for p in paths):
            return cache
    cache = {}

    def _load(p: str):
        im = None
        try:
            buf = np.fromfile(p, dtype=np.uint8)
            if buf.size:
                im = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        except Exception:
            im = None
        if im is None:
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(p)
        return p, im

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for p, im in ex.map(_load, paths):
            cache[p] = im
    if cache_file is not None:
        with Path(cache_file).open("wb") as f:
            pickle.dump(cache, f, protocol=4)
    return cache


def grid_raw_from_uv(eye_x: float, eye_y: float, x0: float, y0: float, side: float) -> tuple[float, float]:
    """Target raw head code in the device convention: u*16384.

    raw=0 is the window top/left edge and raw=8192 is the window centre.
    This matches coordinate_Q16 = centre*65536 + (raw_int16-8192)*4*side.
    One 64-grid pixel is still 256 code units.
    """
    return ((eye_x - x0) / side * 16384.0,
            (eye_y - y0) / side * 16384.0)


def photometric_augment(q: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Apply R1-compatible 0..255-domain photometric augmentation to float array."""
    s = float(strength)
    q = q.astype(np.float64, copy=True)
    if rng.random() < 0.85:
        q = (q - 128.0) * (1.0 + rng.uniform(-0.20, 0.25) * s) + 128.0 + rng.uniform(-18.0, 18.0) * s
        if rng.random() < 0.40 * min(1.0, s):
            gamma = 1.0 + rng.uniform(-0.20, 0.25) * s
            q = 255.0 * np.power(np.clip(q, 0.0, 255.0) / 255.0, gamma)
        if rng.random() < 0.25 * min(1.0, s):
            sigma = rng.uniform(0.35, 1.0) * s
            q = cv2.GaussianBlur(q.astype(np.float32), (3, 3), sigma).astype(np.float64)
        if rng.random() < 0.45 * min(1.0, s):
            sigma = rng.uniform(1.0, 4.5) * s
            q = q + rng.normal(0.0, sigma, size=q.shape)
    return np.clip(q, 0.0, 255.0)


def warp_source_crop_box(gray: np.ndarray, x0: float, y0: float, side: float, *, out: int = 64) -> np.ndarray:
    """Hardware-corner bilinear warp from a (possibly OOB) square source ROI, returns 0..255 float64.

    Coordinates are clamped to image bounds before interpolation (edge replicate).
    """
    H, W = gray.shape
    xs = x0 + np.arange(out, dtype=np.float64) * (side / out)
    ys = y0 + np.arange(out, dtype=np.float64) * (side / out)
    xs = np.clip(xs, 0.0, float(W - 1))
    ys = np.clip(ys, 0.0, float(H - 1))
    x0i = np.floor(xs).astype(np.int64)
    y0i = np.floor(ys).astype(np.int64)
    x1i = np.minimum(x0i + 1, W - 1)
    y1i = np.minimum(y0i + 1, H - 1)
    wx = (xs - x0i)[None, :]
    wy = (ys - y0i)[:, None]
    top = gray[y0i[:, None], x0i[None, :]].astype(np.float64) * (1.0 - wx) + \
        gray[y0i[:, None], x1i[None, :]].astype(np.float64) * wx
    bot = gray[y1i[:, None], x0i[None, :]].astype(np.float64) * (1.0 - wx) + \
        gray[y1i[:, None], x1i[None, :]].astype(np.float64) * wx
    return top * (1.0 - wy) + bot * wy


def q_to_x64(q: np.ndarray, flip: bool = False) -> np.ndarray:
    q = np.clip(q, 0.0, 255.0)
    x64 = np.floor(q * 128.0 + 1e-9).astype(np.float32)
    if flip:
        x64 = np.ascontiguousarray(x64[:, ::-1])
    return x64


def warp_source_crop_x64(
    gray: np.ndarray,
    x0: float,
    y0: float,
    side: float,
    *,
    out: int = 64,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    flip: bool = False,
    aug_strength: float = 1.0,
) -> np.ndarray:
    q = warp_source_crop_box(gray, x0, y0, side, out=out)
    if augment and rng is not None:
        q = photometric_augment(q, rng, aug_strength)
    return q_to_x64(q, flip=flip)


# ---------------- screen-order role assignment ----------------

def screen_eye_roles(group: dict) -> dict:
    """Assign visible eye(s) to P1/P2 by image position (screen-left/right).

    pair: P1 = smaller x, P2 = larger x (near-equal x uses anatomical prior).
    single: if beak visible, eye left of beak -> P1, right of beak -> P2;
            else fallback prior: CUB right_eye->screen-left, left_eye->screen-right.
    """
    eyes = group["eyes"]
    if len(eyes) >= 2:
        a, b = eyes[0], eyes[1]
        # Same-domain annotations carry the human-confirmed screen order
        # explicitly; never silently reorder a human P1/P2 assignment.
        if a.get("role") in ("P1", "P2") and b.get("role") in ("P1", "P2") and a["role"] != b["role"]:
            left = a if a["role"] == "P1" else b
            right = b if left is a else a
            return {"P1": left, "P2": right, "source": "explicit_p1_p2", "mode": "pair",
                    "coordinate_target_available": True}
        dx = a["x"] - b["x"]
        if abs(dx) >= 1e-6:
            left, right = (a, b) if dx < 0 else (b, a)
            src = "pair_x_order"
        else:
            # near-equal x: anatomical prior (right_eye appears screen-left in CUB)
            left = a if a["label"] == "right_eye" else b
            right = b if left is a else a
            src = "pair_equal_x_anatomical_prior"
        return {"P1": left, "P2": right, "source": src, "mode": "pair", "coordinate_target_available": True}
    e = eyes[0]
    if e.get("role") in ("P1", "P2"):
        role = e["role"]
        return {role: e, "source": "explicit_single_role", "mode": "single",
                "other_role": "P2" if role == "P1" else "P1",
                "coordinate_target_available": True}
    beak = group.get("beak")
    if beak is not None and abs(beak[0] - e["x"]) > 1e-6:
        role = "P1" if e["x"] < beak[0] else "P2"
        src = "single_beak_side"
        coords_ok = True
    else:
        role = "P1" if e["label"] == "right_eye" else "P2"
        src = "single_anatomical_prior"
        coords_ok = False
    return {role: e, "source": src, "mode": "single", "other_role": "P2" if role == "P1" else "P1",
            "coordinate_target_available": coords_ok}


def anatomical_role(group: dict) -> tuple[str, str]:
    """Return (role_of_eye0, role_of_eye1) under R1's anatomical mapping (for diagnostics)."""
    eyes = group["eyes"]
    if len(eyes) >= 2:
        # joint pair: both eyes are evaluated; role order only matters per eye label
        return "P1", "P2"
    e = eyes[0]
    return ("P1", "P2") if e["label"] == "left_eye" else ("P2", "P1")


def group_proxy(group: dict) -> dict:
    """Return pair IOD / single-eye IOD proxy for camera-aligned sampling."""
    roles = screen_eye_roles(group)
    if roles["mode"] == "pair":
        a, b = group["eyes"][0], group["eyes"][1]
        iod = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
        midx = (a["x"] + b["x"]) / 2.0
        midy = (a["y"] + b["y"]) / 2.0
        return {"mode": "pair", "iod": iod, "mid": (midx, midy), "proxy_source": "pair_IOD"}
    e = roles["P1"] if "P1" in roles else roles["P2"]
    beak = group.get("beak")
    if beak is not None:
        eb = math.hypot(e["x"] - beak[0], e["y"] - beak[1])
        proxy = float(np.clip(1.78 * eb, 25.0, 150.0))
        src = "eye_beak*1.78"
    else:
        proxy = float(np.clip(group["base_side"] / 3.1, 20.0, 150.0))
        src = "base_side/3.1_fallback"
    return {"mode": "single", "iod": proxy, "proxy_source": src, "mid": (e["x"], e["y"])}


def sample_ratio(rng: np.random.Generator) -> float:
    u = rng.random()
    if u < 0.70:
        return float(np.clip(rng.normal(3.10, 0.28), 2.2, 4.6))
    if u < 0.90:
        return float(rng.uniform(2.4, 4.0))
    return float(rng.uniform(1.8, 5.2))


def sample_center_offset(rng: np.random.Generator, side: float) -> tuple[float, float]:
    u = rng.random()
    if u < 0.65:
        dx = float(np.clip(rng.normal(0.0, 0.065 * side), -0.20 * side, 0.20 * side))
        dy = float(np.clip(rng.normal(0.0, 0.065 * side), -0.20 * side, 0.20 * side))
    elif u < 0.90:
        dx = float(rng.uniform(-0.22, 0.22) * side)
        dy = float(rng.uniform(-0.22, 0.22) * side)
    else:
        dx = float(rng.uniform(-0.32, 0.32) * side)
        dy = float(rng.uniform(-0.32, 0.32) * side)
    return dx, dy


def sample_single_eye_uv(rng: np.random.Generator) -> tuple[float, float]:
    u = rng.random()
    if u < 0.65:
        uu = float(np.clip(rng.normal(0.5, 0.075), 0.28, 0.72))
        vv = float(np.clip(rng.normal(0.5, 0.075), 0.28, 0.72))
    elif u < 0.90:
        uu = float(rng.uniform(0.30, 0.70))
        vv = float(rng.uniform(0.30, 0.70))
    else:
        uu = float(rng.uniform(0.18, 0.82))
        vv = float(rng.uniform(0.18, 0.82))
    return uu, vv


def sample_positive_box(group: dict, rng: np.random.Generator, *, camera_prob: float = 0.78) -> dict:
    """Return crop box + sampling metadata. camera_prob=1.0 for camera-aligned eval."""
    W, H = group["width"], group["height"]
    proxy = group_proxy(group)
    is_camera = rng.random() < camera_prob
    if proxy["mode"] == "pair":
        if is_camera:
            r = sample_ratio(rng)
            iod_eff = max(proxy["iod"], 8.0)
            side = float(np.clip(r * iod_eff, 48.0, 420.0))
            # if IOD is degenerate, fall back to base-side/3.1 scale
            if proxy["iod"] < 8.0:
                side = float(np.clip(r * max(group["base_side"] / 3.1, 8.0), 48.0, 420.0))
            dx, dy = sample_center_offset(rng, side)
            cx, cy = proxy["mid"][0] + dx, proxy["mid"][1] + dy
            x0, y0 = cx - side / 2.0, cy - side / 2.0
            tag = "camera_pair"
        else:
            a, b = group["eyes"][0], group["eyes"][1]
            exs = [a["x"], b["x"]]
            eys = [a["y"], b["y"]]
            span = max(max(exs) - min(exs), max(eys) - min(eys))
            iod = proxy["iod"]
            side = max(group["base_side"] * math.exp(rng.normal(0.0, 0.18)),
                       span * 1.45 + 52.0, iod * 1.35 + 52.0)
            side = float(np.clip(side, 96.0, 420.0))
            margin = 0.06 * side
            xlo = max(exs) + margin - side
            xhi = min(exs) - margin
            ylo = max(eys) + margin - side
            yhi = min(eys) - margin
            if xhi < xlo:
                side += (xlo - xhi) + 8.0
                margin = 0.06 * side
                xlo = max(exs) + margin - side
                xhi = min(exs) - margin
            if yhi < ylo:
                side += (ylo - yhi) + 8.0
                margin = 0.06 * side
                ylo = max(eys) + margin - side
                yhi = min(eys) - margin
            x0 = float(rng.uniform(xlo, xhi))
            y0 = float(rng.uniform(ylo, yhi))
            tag = "broad_pair"
    else:
        e = proxy["mid"]
        if is_camera:
            r = sample_ratio(rng)
            side = float(np.clip(r * max(proxy["iod"], 8.0), 64.0, 420.0))
            uu, vv = sample_single_eye_uv(rng)
            x0, y0 = e[0] - uu * side, e[1] - vv * side
            tag = "camera_single"
        else:
            side = float(np.clip(group["base_side"] * math.exp(rng.normal(0.0, 0.16)), 100.0, 360.0))
            if rng.random() < 0.5:
                uu, vv = float(rng.uniform(0.14, 0.86)), float(rng.uniform(0.14, 0.86))
            else:
                uu = float(np.clip(rng.normal(0.5, 0.17), 0.14, 0.86))
                vv = float(np.clip(rng.normal(0.5, 0.17), 0.14, 0.86))
            x0, y0 = e[0] - uu * side, e[1] - vv * side
            tag = "broad_single"
    return {
        "x0": float(x0), "y0": float(y0), "side": float(side),
        "tag": tag, "camera_aligned": bool(is_camera),
        "mode": proxy["mode"], "proxy_iod": float(proxy["iod"]),
        "ratio_side_over_iod": float(side / max(proxy["iod"], 1e-6)),
    }


def targets_from_box(group: dict, x0: float, y0: float, side: float, flip: bool) -> dict:
    """Build P1/P2/P3 targets (raw code units) and masks; screen-left/right order."""
    roles = screen_eye_roles(group)
    coords_ok = bool(roles.get("coordinate_target_available", True))
    p = {"P1": [0.0, 0.0], "P2": [0.0, 0.0]}
    m = {"P1": 0.0, "P2": 0.0}
    for role in ("P1", "P2"):
        e = roles.get(role)
        if e is None or not coords_ok:
            continue
        u = (e["x"] - x0) / side
        v = (e["y"] - y0) / side
        if 0.015 <= u <= 0.985 and 0.015 <= v <= 0.985:
            hx, hy = grid_raw_from_uv(e["x"], e["y"], x0, y0, side)
            p[role] = [hx, hy]
            m[role] = 1.0
    p3 = [0.0, 0.0]
    m3 = 0.0
    if group.get("beak") is not None:
        bx, by = group["beak"]
        u = (bx - x0) / side
        v = (by - y0) / side
        if 0.03 <= u <= 0.97 and 0.03 <= v <= 0.97:
            hx, hy = grid_raw_from_uv(bx, by, x0, y0, side)
            p3 = [hx, hy]
            m3 = 1.0
    p1 = p["P1"]; p2 = p["P2"]; m1 = m["P1"]; m2 = m["P2"]
    if flip:
        # Horizontal mirror under raw=0..16384 (not centre=0): x -> 16384-x.
        p1, p2 = [16384.0 - p2[0], p2[1]], [16384.0 - p1[0], p1[1]]
        m1, m2 = m2, m1
        p3 = [16384.0 - p3[0], p3[1]]
    return {
        "p1": p1, "p2": p2, "p3": p3,
        "m1": float(m1), "m2": float(m2), "m3": float(m3),
    }


# ---------------- camera frame cropping ----------------

class CameraFrames:
    """Lazy loader for the 13 main same-frame Y0 snapshots with b0 clamp."""

    def __init__(self, camera_dir: Path = CAMERA_DIR):
        self.frames: dict[str, dict] = {}
        dirs = sorted(p for p in Path(camera_dir).iterdir()
                      if p.is_dir() and p.name.endswith("_good") and "_diag_" not in p.name)
        for d in dirs:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            Y0 = np.load(d / "Y0.npy")
            b0 = meta["param"]["b0"]
            s0 = meta["s0"]
            self.frames[d.name] = {
                "name": d.name,
                "dir": str(d),
                "Y0": Y0,
                "meta": meta,
                "b0w": int(b0["w"]),
                "b0h": int(b0["h"]),
                "s0x0": int(s0["x0"]),
                "s0y0": s32(int(s0["y0"])),
            }

    def crop(self, name: str, cx: float, cy: float, side: int) -> np.ndarray:
        f = self.frames[name]
        side = int(side)
        left = int(cx) - side // 2
        top = int(cy) - side // 2
        gx = np.clip(np.arange(left, left + side, dtype=np.int64), 0, f["b0w"] - 1)
        gy = np.clip(np.arange(top, top + side, dtype=np.int64), 0, f["b0h"] - 1)
        ix = gx - f["s0x0"]
        iy = gy - f["s0y0"]
        Y0 = f["Y0"]
        if ix.min() < 0 or ix.max() >= Y0.shape[1] or iy.min() < 0 or iy.max() >= Y0.shape[0]:
            raise ValueError(f"{name}: candidate ROI not covered by Y0 snapshot")
        return np.ascontiguousarray(Y0[np.ix_(iy, ix)])


class AuxFrames:
    """Full-frame auxiliary camera preview negatives (from a7r3a-photos)."""

    def __init__(self, frames_json: Path | None = None):
        self.frames: dict[str, dict] = {}
        p = frames_json or (DATASET_DIR / "camera_aux_frames.json")
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8")):
                img = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise FileNotFoundError(r["path"])
                key = r.get("name", Path(r["path"]).stem)
                self.frames[key] = {"name": key, "path": r["path"], "img": img,
                                    "w": int(img.shape[1]), "h": int(img.shape[0])}

    def crop(self, frame: str, cx: float, cy: float, side: int) -> np.ndarray:
        f = self.frames[frame]
        img = f["img"]; h, w = img.shape
        side = int(side)
        left = int(cx) - side // 2
        top = int(cy) - side // 2
        gx = np.clip(np.arange(left, left + side, dtype=np.int64), 0, w - 1)
        gy = np.clip(np.arange(top, top + side, dtype=np.int64), 0, h - 1)
        return np.ascontiguousarray(img[np.ix_(gy, gx)])


def camera_crop_x64(crop_u8: np.ndarray, *, augment: bool, rng: np.random.Generator | None, flip: bool, aug_strength: float) -> np.ndarray:
    q = crop_u8.astype(np.float64)
    if augment and rng is not None:
        q = photometric_augment(q, rng, aug_strength)
    # resize to 64x64 using hardware corner bilinear convention (input crop is side x side)
    H, W = q.shape
    xs = np.arange(64, dtype=np.float64) * (W / 64.0)
    ys = np.arange(64, dtype=np.float64) * (H / 64.0)
    x0i = np.floor(xs).astype(np.int64); y0i = np.floor(ys).astype(np.int64)
    x1i = np.minimum(x0i + 1, W - 1); y1i = np.minimum(y0i + 1, H - 1)
    wx = (xs - x0i)[None, :]; wy = (ys - y0i)[:, None]
    top = q[y0i[:, None], x0i[None, :]] * (1.0 - wx) + q[y0i[:, None], x1i[None, :]] * wx
    bot = q[y1i[:, None], x0i[None, :]] * (1.0 - wx) + q[y1i[:, None], x1i[None, :]] * wx
    return q_to_x64(top * (1.0 - wy) + bot * wy, flip=flip)


# ---------------- dataset ----------------

class R3TrainDataset(Dataset):
    """R2-compatible mixed dataset with text/UI and optional same-domain positives."""

    def __init__(
        self,
        pos_groups: list[dict],
        neg_official: list[dict],
        neg_hard: list[dict],
        cache: dict[str, np.ndarray],
        *,
        neg_camera: list[dict] | None = None,
        camera_frames: CameraFrames | None = None,
        neg_aux: list[dict] | None = None,
        aux_frames: AuxFrames | None = None,
        neg_textui: list[dict] | None = None,
        neg_synth_paths: list[str] | None = None,
        same_domain_groups: list[dict] | None = None,
        same_domain_prob: float = 0.0,
        seed: int = 0,
        n_off_neg: int = 800,
        n_hard_neg: int = 1000,
        n_cam_neg: int = 1300,
        n_aux_neg: int = 700,
        n_textui_neg: int = 0,
        n_synth_neg: int = 400,
        pair_repeat: int = 8,
        camera_prob: float = 0.78,
        aug_strength: float = 1.0,
        camera_aug_strength: float = 0.75,
        single_dual_head: bool = False,
        neg_weights: dict | None = None,
    ):
        self.pos_groups = []
        self.pair_repeat = int(pair_repeat)
        for g in pos_groups:
            reps = self.pair_repeat if g["mode"] == "pair" else 1
            self.pos_groups.extend([g] * reps)
        self.sd_groups = []
        for g in (same_domain_groups or []):
            reps = 1 if g["mode"] == "single" else max(1, int(pair_repeat))
            self.sd_groups.extend([g] * reps)
        self.same_domain_prob = float(np.clip(same_domain_prob, 0.0, 1.0)) if self.sd_groups else 0.0
        self.neg_official = neg_official
        self.neg_hard = neg_hard
        self.neg_camera = neg_camera or []
        self.neg_aux = neg_aux or []
        self.neg_textui = neg_textui or []
        self.neg_synth_paths = neg_synth_paths or []
        self.camera_frames = camera_frames
        self.aux_frames = aux_frames
        self.cache = cache
        self.seed = int(seed)
        self.epoch = 0
        self.camera_prob = float(camera_prob)
        self.aug_strength = float(aug_strength)
        self.camera_aug_strength = float(camera_aug_strength)
        self.single_dual_head = bool(single_dual_head)
        self.neg_weights = {"off": 0.8, "hard": 1.0, "cam": 1.7, "aux": 1.3,
                            "synth": 0.6, "textui": 2.0}
        if neg_weights:
            self.neg_weights.update({k: float(v) for k, v in neg_weights.items() if v is not None})
        self.n_off_neg = min(n_off_neg, len(neg_official))
        self.n_hard_neg = min(n_hard_neg, len(neg_hard))
        self.n_cam_neg = min(n_cam_neg, len(self.neg_camera))
        self.n_aux_neg = min(n_aux_neg, len(self.neg_aux))
        self.n_textui_neg = min(n_textui_neg, len(self.neg_textui))
        self.n_synth_neg = min(n_synth_neg, len(self.neg_synth_paths))
        self.neg_sample: list[tuple[str, int, int, float]] = []
        self.resample_negatives(0)

    def resample_negatives(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = np.random.default_rng(self.seed * 100003 + epoch * 7919 + 17)
        sample: list[tuple[str, int, int, float]] = []
        def add(source: str, n: int, arr_len: int, code: int, weight: float):
            if n <= 0 or arr_len <= 0:
                return
            idx = rng.choice(arr_len, size=n, replace=False if n <= arr_len else True)
            sample.extend((source, int(i), code, weight) for i in idx)
        add("off", self.n_off_neg, len(self.neg_official), 1, self.neg_weights["off"])
        add("hard", self.n_hard_neg, len(self.neg_hard), 2, self.neg_weights["hard"])
        add("cam", self.n_cam_neg, len(self.neg_camera), 3, self.neg_weights["cam"])
        add("aux", self.n_aux_neg, len(self.neg_aux), 4, self.neg_weights["aux"])
        add("synth", self.n_synth_neg, len(self.neg_synth_paths), 5, self.neg_weights["synth"])
        add("textui", self.n_textui_neg, len(self.neg_textui), 6, self.neg_weights["textui"])
        self.neg_sample = sample

    def __len__(self) -> int:
        return len(self.pos_groups) + len(self.sd_groups) + len(self.neg_sample)

    def _sample_positive(self, group: dict, rng: np.random.Generator):
        box = sample_positive_box(group, rng, camera_prob=self.camera_prob)
        x0, y0, side = box["x0"], box["y0"], box["side"]
        flip = bool(rng.random() < 0.5)
        gray = self.cache[group["image"]]
        x64 = warp_source_crop_x64(gray, x0, y0, side, augment=True, rng=rng, flip=flip,
                                   aug_strength=self.aug_strength)
        tgt = targets_from_box(group, x0, y0, side, flip)
        roles = screen_eye_roles(group)
        if self.single_dual_head and group["mode"] == "single" and roles.get("coordinate_target_available", True):
            # ablation option only: supervise the visible eye on both heads
            roles = screen_eye_roles(group)
            e = roles.get("P1") or roles.get("P2")
            u = (e["x"] - x0) / side; v = (e["y"] - y0) / side
            if 0.015 <= u <= 0.985 and 0.015 <= v <= 0.985:
                hx, hy = grid_raw_from_uv(e["x"], e["y"], x0, y0, side)
                if flip:
                    hx = 16384.0 - hx
                tgt = {"p1": [hx, hy], "p2": [hx, hy], "p3": tgt["p3"],
                       "m1": 1.0, "m2": 1.0, "m3": tgt["m3"]}
        return {
            "x64": torch.from_numpy(x64).unsqueeze(0),
            "p1": torch.tensor(tgt["p1"], dtype=torch.float32),
            "p2": torch.tensor(tgt["p2"], dtype=torch.float32),
            "p3": torch.tensor(tgt["p3"], dtype=torch.float32),
            "m1": torch.tensor(tgt["m1"], dtype=torch.float32),
            "m2": torch.tensor(tgt["m2"], dtype=torch.float32),
            "m3": torch.tensor(tgt["m3"], dtype=torch.float32),
            "is_pos": torch.tensor(1.0, dtype=torch.float32),
            "neg_kind": torch.tensor(0, dtype=torch.int64),
            "neg_weight": torch.tensor(1.0, dtype=torch.float32),
        }

    def _neg_common(self, x64: np.ndarray, code: int, weight: float):
        return {
            "x64": torch.from_numpy(x64).unsqueeze(0),
            "p1": torch.zeros(2, dtype=torch.float32),
            "p2": torch.zeros(2, dtype=torch.float32),
            "p3": torch.zeros(2, dtype=torch.float32),
            "m1": torch.tensor(0.0, dtype=torch.float32),
            "m2": torch.tensor(0.0, dtype=torch.float32),
            "m3": torch.tensor(0.0, dtype=torch.float32),
            "is_pos": torch.tensor(0.0, dtype=torch.float32),
            "neg_kind": torch.tensor(int(code), dtype=torch.int64),
            "neg_weight": torch.tensor(float(weight), dtype=torch.float32),
        }

    def _sample_negative(self, source: str, idx: int, code: int, weight: float, rng: np.random.Generator):
        if source in ("off", "hard"):
            row = (self.neg_official if source == "off" else self.neg_hard)[idx]
            gray = self.cache[row["image"]]
            H, W = gray.shape
            x0 = float(row["x0"]); y0 = float(row["y0"]); side = float(row["side"])
            side = float(np.clip(side * rng.uniform(0.88, 1.15), 72.0, min(W, H)))
            cx = x0 + float(row["side"]) / 2.0 + rng.uniform(-0.12, 0.12) * side
            cy = y0 + float(row["side"]) / 2.0 + rng.uniform(-0.12, 0.12) * side
            x0 = float(np.clip(cx - side / 2.0, 0.0, max(0.0, W - side)))
            y0 = float(np.clip(cy - side / 2.0, 0.0, max(0.0, H - side)))
            flip = bool(rng.random() < 0.5)
            x64 = warp_source_crop_x64(gray, x0, y0, side, augment=True, rng=rng, flip=flip,
                                       aug_strength=self.aug_strength)
            return self._neg_common(x64, code, weight)
        if source == "textui":
            row = self.neg_textui[idx]
            gray = self.cache[row["image"]]
            H, W = gray.shape
            x0 = float(row.get("x0", 0.0)); y0 = float(row.get("y0", 0.0))
            base = float(row.get("side", min(H, W)))
            side = float(np.clip(base * rng.uniform(0.94, 1.08), 64.0, float(min(W, H))))
            cx = x0 + base / 2.0 + rng.uniform(-0.04, 0.04) * side
            cy = y0 + base / 2.0 + rng.uniform(-0.04, 0.04) * side
            x0 = float(np.clip(cx - side / 2.0, 0.0, max(0.0, W - side)))
            y0 = float(np.clip(cy - side / 2.0, 0.0, max(0.0, H - side)))
            # Screen/UI text is not horizontally mirrored on the device.
            x64 = warp_source_crop_x64(gray, x0, y0, side, augment=True, rng=rng, flip=False,
                                       aug_strength=self.camera_aug_strength)
            return self._neg_common(x64, code, weight)
        if source == "cam":
            row = self.neg_camera[idx]
            crop = self.camera_frames.crop(row["sample"], float(row["cx"]), float(row["cy"]), int(row["side"]))
            x64 = camera_crop_x64(crop, augment=True, rng=rng, flip=False, aug_strength=self.camera_aug_strength)
            return self._neg_common(x64, code, weight)
        if source == "aux":
            row = self.neg_aux[idx]
            crop = self.aux_frames.crop(row["frame"], float(row["cx"]), float(row["cy"]), int(row["side"]))
            x64 = camera_crop_x64(crop, augment=True, rng=rng, flip=False, aug_strength=self.camera_aug_strength)
            return self._neg_common(x64, code, weight)
        if source == "synth":
            p = self.neg_synth_paths[idx]
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise FileNotFoundError(p)
            H, W = im.shape
            side = float(min(H, W))
            x0 = float(rng.uniform(0, max(0.0, W - side)))
            y0 = float(rng.uniform(0, max(0.0, H - side)))
            flip = bool(rng.random() < 0.5)
            x64 = warp_source_crop_x64(im, x0, y0, side, augment=True, rng=rng, flip=flip,
                                       aug_strength=self.aug_strength)
            return self._neg_common(x64, code, weight)
        raise ValueError(source)

    def __getitem__(self, idx: int):
        n_pos = len(self.pos_groups) + len(self.sd_groups)
        if idx < n_pos:
            rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + idx * 9176 + 3)
            use_sd = bool(self.sd_groups) and ((not self.pos_groups) or rng.random() < self.same_domain_prob)
            pool = self.sd_groups if use_sd else self.pos_groups
            j = int(rng.integers(len(pool)))
            return self._sample_positive(pool[j], rng)
        j = idx - n_pos
        source, ni, code, weight = self.neg_sample[j]
        rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + (n_pos + j) * 9176 + 5)
        return self._sample_negative(source, ni, code, weight, rng)


__all__ = [
    "read_csv", "load_cub_annotations", "load_cub_groups", "load_manifest_rows", "load_neg_rows",
    "preload_images", "warp_source_crop_x64", "warp_source_crop_box", "photometric_augment", "q_to_x64",
    "grid_raw_from_uv", "screen_eye_roles", "anatomical_role", "group_proxy", "sample_ratio",
    "sample_center_offset", "sample_single_eye_uv", "sample_positive_box", "targets_from_box",
    "CameraFrames", "AuxFrames", "camera_crop_x64", "R3TrainDataset",
    "CUB", "LOCAL", "R1", "R2", "R3", "DATASET_DIR", "WORK", "CAMERA_DIR", "CAMERA_HELDOUT",
]
