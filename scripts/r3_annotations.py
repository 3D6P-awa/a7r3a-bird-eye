#!/usr/bin/env python3
"""Validate/convert A7R3A same-domain annotation JSON/CSV into train/val manifests.

Never fabricates labels. If no annotation file is supplied, writes an explicit
ANNOTATIONS_MISSING status and leaves training/selection untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
OUT_DIR = R3 / "dataset"
REPORT_DIR = R3 / "reports"
MANIFEST_COLS = [
    "image", "width", "height", "p1_x", "p1_y", "p2_x", "p2_y", "p3_x", "p3_y",
    "eye_count", "visible_side", "label_quality", "reviewer", "notes",
    "source_group", "split", "file_name",
]


def _side_norm(v) -> str:
    s = str(v or "").strip().lower()
    if s in ("screen_left", "left", "p1", "l"):
        return "screen_left"
    if s in ("screen_right", "right", "p2", "r"):
        return "screen_right"
    return ""


def _coord(rec: dict, prefix: str) -> tuple[float, float] | None:
    xv = rec.get(f"{prefix}_x", "")
    yv = rec.get(f"{prefix}_y", "")
    xs, ys = str(xv).strip(), str(yv).strip()
    if not xs and not ys:
        return None
    if not xs or not ys:
        raise ValueError(f"incomplete {prefix} coordinate: x={xs!r} y={ys!r}")
    return float(xs), float(ys)


def _validate_point(pt, W: int, H: int, label: str) -> tuple[float, float]:
    x, y = float(pt[0]), float(pt[1])
    if not (0.0 <= x <= W - 1.0 and 0.0 <= y <= H - 1.0):
        raise ValueError(f"{label}=({x},{y}) outside image bounds {W}x{H}")
    return x, y


def _image_size(image_path: str, fallback: tuple[int, int]) -> tuple[int, int]:
    p = Path(image_path)
    if p.exists():
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            return int(im.width), int(im.height)
    return int(fallback[0]), int(fallback[1])


def _normalize_record(rec: dict, *, source: str, image_meta: dict | None = None) -> dict:
    """Normalize JSON annotation record or canonical CSV row."""
    image_meta = image_meta or {}
    image = str(rec.get("image") or image_meta.get("path") or "").strip()
    if not image and not image_meta.get("path"):
        raise ValueError("annotation record has no image path/name")
    known = image_meta.get("known")
    # Resolve the actual image through the pack index when the exported path
    # contains a mojibake/copy variation. Prefer the HTML annotation key's
    # pack name, then the record basename, then a still-valid raw path.
    rec_name = Path(image).name if image else ""
    meta_name = image_meta.get("name") or ""
    resolved = None
    if known:
        for nm in (rec_name, meta_name):
            if nm and nm in known:
                resolved = str(known[nm]); break
    if resolved is None:
        if image and Path(image).exists():
            resolved = image
        elif image_meta.get("path"):
            resolved = str(image_meta["path"])
    image = resolved or image
    name = Path(image).name
    W, H = int(float(rec.get("width") or image_meta.get("width") or 0)), int(float(rec.get("height") or image_meta.get("height") or 0))
    if W <= 0 or H <= 0:
        W, H = _image_size(image, (W, H))
    elif Path(image).exists():
        iw, ih = _image_size(image, (W, H))
        if (iw, ih) != (W, H) and image_meta.get("width"):
            # Trust the pack metadata if the annotation width/height is stale,
            # but reject an actual size mismatch against the source image.
            if iw == int(image_meta["width"]) and ih == int(image_meta["height"]):
                W, H = iw, ih
            else:
                raise ValueError(f"{name}: size mismatch annotation={W}x{H} source={iw}x{ih}")

    eye_count_raw = rec.get("eye_count", rec.get("eyeCount", ""))
    eye_count = int(float(eye_count_raw)) if str(eye_count_raw).strip() else None
    side = _side_norm(rec.get("visible_side", rec.get("visSide", "")))
    repo_meta = {
        "label_quality": str(rec.get("label_quality", "") or "").strip(),
        "reviewer": str(rec.get("reviewer", "") or "").strip(),
        "notes": str(rec.get("notes", "") or "").strip(),
        "source_group": str(rec.get("source_group", "") or Path(image).parent.name).strip(),
    }

    if source == "json":
        pts = rec.get("pts") or []
        pts = [(float(p["x"]), float(p["y"])) for p in pts if p and p.get("x") is not None and p.get("y") is not None]
        if eye_count is None:
            eye_count = 2 if len(pts) >= 2 else 1 if len(pts) == 1 else 0
        if eye_count == 2:
            if len(pts) < 2:
                raise ValueError(f"{name}: eye_count=2 needs P1 and P2 points (got {len(pts)})")
            p1 = _validate_point(pts[0], W, H, "P1")
            p2 = _validate_point(pts[1], W, H, "P2")
            p3 = _validate_point(pts[2], W, H, "P3") if len(pts) >= 3 else None
        elif eye_count == 1:
            if len(pts) < 1:
                raise ValueError(f"{name}: eye_count=1 needs a visible-eye point")
            if side not in ("screen_left", "screen_right"):
                raise ValueError(f"{name}: single-eye annotation needs visible_side screen_left/screen_right")
            # HTML JSON uses pts[0] for the visible eye; an optional pts[1] is
            # interpreted as P3 beak when only one eye was clicked.
            eye = _validate_point(pts[0], W, H, "visible_eye")
            p1, p2 = (eye, None) if side == "screen_left" else (None, eye)
            p3 = _validate_point(pts[1], W, H, "P3") if len(pts) >= 2 else None
        else:
            raise ValueError(f"{name}: unsupported eye_count={eye_count}")
    else:
        p1 = _coord(rec, "p1")
        p2 = _coord(rec, "p2")
        p3 = _coord(rec, "p3")
        if p1 is not None:
            p1 = _validate_point(p1, W, H, "P1")
        if p2 is not None:
            p2 = _validate_point(p2, W, H, "P2")
        if p3 is not None:
            p3 = _validate_point(p3, W, H, "P3")
        if eye_count is None:
            eye_count = 2 if (p1 is not None and p2 is not None) else 1 if (p1 is not None or p2 is not None) else 0
        if eye_count == 2:
            if p1 is None or p2 is None:
                raise ValueError(f"{name}: eye_count=2 needs p1_x/p1_y and p2_x/p2_y")
        elif eye_count == 1:
            if side not in ("screen_left", "screen_right"):
                raise ValueError(f"{name}: single-eye annotation needs visible_side screen_left/screen_right")
            present = [pt for pt in (p1, p2) if pt is not None]
            if len(present) != 1:
                raise ValueError(f"{name}: single-eye CSV must have exactly one of P1/P2 populated (or use JSON)")
            # HTML CSV writes the single visible eye into p1 regardless of
            # visible_side; canonical CSV may already place it in P1 or P2.
            eye = present[0]
            p1, p2 = (eye, None) if side == "screen_left" else (None, eye)
        else:
            raise ValueError(f"{name}: unsupported eye_count={eye_count}")
    if p1 is not None and p2 is not None and p1[0] >= p2[0] - 1.0:
        raise ValueError(f"{name}: protocol requires P1=screen-left < P2=screen-right (got {p1[0]:.2f}, {p2[0]:.2f})")
    row = {
        "image": image, "width": W, "height": H,
        "p1_x": "" if p1 is None else f"{p1[0]:.2f}",
        "p1_y": "" if p1 is None else f"{p1[1]:.2f}",
        "p2_x": "" if p2 is None else f"{p2[0]:.2f}",
        "p2_y": "" if p2 is None else f"{p2[1]:.2f}",
        "p3_x": "" if p3 is None else f"{p3[0]:.2f}",
        "p3_y": "" if p3 is None else f"{p3[1]:.2f}",
        "eye_count": eye_count,
        "visible_side": side if eye_count == 1 else "",
        "label_quality": repo_meta["label_quality"],
        "reviewer": repo_meta["reviewer"],
        "notes": repo_meta["notes"],
        "source_group": repo_meta["source_group"],
        "split": "",
        "file_name": name,
    }
    return row


def load_pack_index() -> dict:
    out = {"known": {}, "by_name": {}}
    candidates = [
        R2 / "work" / "annotation_pack" / "images.json",
        R3 / "work" / "annotation_pack_r3" / "images.json",
    ]
    for p in candidates:
        if not p.exists():
            continue
        items = json.loads(p.read_text(encoding="utf-8"))
        for it in items:
            name = it.get("name") or Path(it.get("path", "")).name
            path = it.get("path")
            if name and path:
                out["known"][name] = path
                out["by_name"][name] = it
    return out


def find_annotation_inputs() -> list[Path]:
    pats = [
        R3 / "dataset" / "a7r3a_annotations*.json",
        R3 / "dataset" / "a7r3a_annotations*.csv",
        R3 / "dataset" / "*annotations*.json",
        R3 / "dataset" / "*annotations*.csv",
        R2 / "dataset" / "a7r3a_annotations*.json",
        R2 / "dataset" / "a7r3a_annotations*.csv",
        ROOT / "a7r3a_annotations*.json",
        ROOT / "a7r3a_annotations*.csv",
    ]
    found = []
    for pat in pats:
        for p in sorted(Path(pat.parent).glob(pat.name)):
            if p.is_file() and p not in found and "template" not in p.name.lower():
                found.append(p)
    return found


def load_annotations(paths: list[Path]) -> tuple[list[dict], list[str]]:
    index = load_pack_index()
    rows_by_name: dict[str, dict] = {}
    sources = []
    for p in paths:
        suffix = p.suffix.lower()
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            images = data.get("images") or []
            by_name = {}
            for it in images:
                nm = it.get("name") or Path(it.get("path", "")).name
                by_name[nm] = it
            anns = data.get("annotations") or {}
            items = anns.items() if isinstance(anns, dict) else [(None, a) for a in anns]
            for key, rec in items:
                if not isinstance(rec, dict):
                    continue
                nm = key or Path(rec.get("image", "")).name
                meta = None
                if nm in by_name:
                    it = by_name[nm]
                    meta = {"name": nm, "path": index["known"].get(nm, it.get("path")),
                            "width": it.get("width"), "height": it.get("height"),
                            "known": index["known"]}
                else:
                    meta = {"known": index["known"]}
                out = _normalize_record(rec, source="json", image_meta=meta)
                if not (out["p1_x"] or out["p2_x"]):
                    continue  # untouched/empty annotation placeholder
                _merge_row(rows_by_name, out, str(p))
            sources.append(str(p))
        elif suffix == ".csv":
            with p.open(encoding="utf-8-sig", newline="") as f:
                for rec in csv.DictReader(f):
                    if not (str(rec.get("p1_x", "")).strip() or str(rec.get("p2_x", "")).strip()):
                        continue
                    meta = {"known": index["known"]}
                    out = _normalize_record(rec, source="csv", image_meta=meta)
                    _merge_row(rows_by_name, out, str(p))
            sources.append(str(p))
    return list(rows_by_name.values()), sources


def _merge_row(store: dict, out: dict, source: str) -> None:
    key = out["file_name"]
    if key in store:
        prev = store[key]
        coord_keys = ["p1_x", "p1_y", "p2_x", "p2_y", "p3_x", "p3_y", "eye_count", "visible_side"]
        for k in coord_keys:
            if str(prev.get(k, "")) != str(out.get(k, "")):
                raise ValueError(f"{key}: conflicting annotations between sources (field {k}: {prev.get(k)!r} vs {out.get(k)!r}; {source})")
        for k in ("label_quality", "reviewer", "notes", "source_group"):
            if not prev.get(k) and out.get(k):
                prev[k] = out[k]
        return
    store[key] = out


def split_and_write(rows: list[dict], out_dir: Path, *, val_fraction: float = 0.25,
                    split_seed: int = 20261229, val_images: list[str] | None = None) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r.get("source_group", ""), r["file_name"]))
    n = len(rows)
    val_set = set(val_images or [])
    if val_set:
        unknown = sorted(val_set - {r["file_name"] for r in rows})
        if unknown:
            raise ValueError(f"val_images not present in annotations: {unknown}")
    elif n >= 2 and val_fraction > 0:
        n_val = int(np.clip(round(n * float(val_fraction)), 1, n - 1))
        order = np.random.default_rng(int(split_seed)).permutation(n)
        # File order is deterministic; select val indices from permuted order.
        val_idx = set(int(i) for i in order[:n_val])
        val_set = {rows[i]["file_name"] for i in val_idx}
    elif val_fraction >= 1.0:
        val_set = {r["file_name"] for r in rows}
    for r in rows:
        r["split"] = "val" if r["file_name"] in val_set else "train"
    manifest = out_dir / "a7r3a_annotations_manifest.csv"
    train_csv = out_dir / "same_domain_train.csv"
    val_csv = out_dir / "same_domain_val.csv"
    for path, subset in ((manifest, rows), (train_csv, [r for r in rows if r["split"] == "train"]),
                         (val_csv, [r for r in rows if r["split"] == "val"])):
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
            w.writeheader(); w.writerows(subset)
    return {
        "n_images": n, "n_pair": sum(int(r["eye_count"]) == 2 for r in rows),
        "n_single": sum(int(r["eye_count"]) == 1 for r in rows),
        "n_train": sum(r["split"] == "train" for r in rows),
        "n_val": sum(r["split"] == "val" for r in rows),
        "train_images": [r["file_name"] for r in rows if r["split"] == "train"],
        "val_images": [r["file_name"] for r in rows if r["split"] == "val"],
        "manifest": str(manifest), "train_csv": str(train_csv), "val_csv": str(val_csv),
    }


def write_status(inputs: list[Path], rows: list[dict], *, status: str, note: str, extra: dict | None = None) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": status,
        "note": note,
        "inputs_checked": [str(p) for p in inputs],
        "inputs_found": [str(p) for p in inputs if p.exists()],
        "annotated_images": len(rows),
        "n_pair": sum(int(r.get("eye_count", 0)) == 2 for r in rows),
        "n_single": sum(int(r.get("eye_count", 0)) == 1 for r in rows),
        "r2_template": str(R2 / "dataset" / "a7r3a_annotation_template.csv"),
        "r2_pack": str(R2 / "work" / "annotation_pack" / "index.html"),
    }
    if extra:
        payload.update(extra)
    (REPORT_DIR / "annotation_status.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("status", "annotated_images", "n_pair", "n_single", "note")}, ensure_ascii=False))


def selftest() -> int:
    """Validate JSON/CSV parsing and manifest conversion on synthetic fixtures only."""
    with tempfile.TemporaryDirectory(prefix="r3_annot_selftest_") as td:
        td = Path(td)
        img = td / "dummy_bird.jpg"
        Image.new("RGB", (1000, 600), (120, 120, 120)).save(img)
        data = {
            "schema": "a7r3a_bird_annotation_r2_v1",
            "images": [{"name": img.name, "path": str(img), "width": 1000, "height": 600}],
            "annotations": {
                img.name: {
                    "image": str(img), "width": 1000, "height": 600,
                    "eyeCount": "2", "reviewer": "selftest", "notes": "synthetic",
                    "pts": [{"x": 300, "y": 200}, {"x": 500, "y": 210}, {"x": 410, "y": 360}],
                }
            },
        }
        jp = td / "annot.json"; jp.write_text(json.dumps(data), encoding="utf-8")
        rows, _ = load_annotations([jp])
        assert len(rows) == 1 and rows[0]["eye_count"] == 2 and rows[0]["p1_x"] == "300.00"
        assert rows[0]["p3_x"] == "410.00"
        # Single-eye JSON placed in P2 by visible_side.
        img2 = td / "single.jpg"; Image.new("RGB", (800, 500)).save(img2)
        data2 = {
            "schema": "a7r3a_bird_annotation_r2_v1",
            "images": [{"name": img2.name, "path": str(img2), "width": 800, "height": 500}],
            "annotations": {img2.name: {"image": str(img2), "width": 800, "height": 500,
                                         "eyeCount": "1", "visSide": "screen_right",
                                         "reviewer": "selftest", "pts": [{"x": 421, "y": 222}]}},
        }
        jp2 = td / "annot2.json"; jp2.write_text(json.dumps(data2), encoding="utf-8")
        rows2, _ = load_annotations([jp2])
        assert len(rows2) == 1 and rows2[0]["p1_x"] == "" and rows2[0]["p2_x"] == "421.00"
        # CSV single-eye (HTML export puts the point in p1 regardless of side).
        cp = td / "annot.csv"
        with cp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image", "width", "height", "p1_x", "p1_y", "p2_x", "p2_y",
                                              "p3_x", "p3_y", "eye_count", "visible_side", "reviewer", "notes"])
            w.writeheader(); w.writerow({"image": str(img2), "width": 800, "height": 500,
                                         "p1_x": 422, "p1_y": 223, "p2_x": "", "p2_y": "", "p3_x": "", "p3_y": "",
                                         "eye_count": 1, "visible_side": "screen_right", "reviewer": "selftest", "notes": "csv"})
        rows3, _ = load_annotations([cp])
        assert rows3[0]["p1_x"] == "" and rows3[0]["p2_x"] == "422.00"
        # Side ordering must be strict P1=screen-left.
        bad = dict(data["annotations"][img.name]); bad["pts"] = [{"x": 500, "y": 210}, {"x": 300, "y": 200}]
        jbad = td / "bad.json"; jbad.write_text(json.dumps({"images": data["images"], "annotations": {img.name: bad}}), encoding="utf-8")
        try:
            load_annotations([jbad]); raise AssertionError("reversed P1/P2 must fail")
        except ValueError:
            pass
        out = td / "out"
        conv = split_and_write(rows2 + [dict(r, file_name="dummy_bird.jpg", image=str(img)) for r in rows], out,
                               val_fraction=0.5, split_seed=1)
        assert conv["n_images"] == 2 and conv["n_val"] == 1 and conv["n_train"] == 1
        from r3_same_domain import load_same_domain_groups
        gs = load_same_domain_groups(Path(conv["manifest"]))
        assert len(gs) == 2 and sorted(g["mode"] for g in gs) == ["pair", "single"]
        # Re-check P1/P2 explicit roles survived.
        single = [g for g in gs if g["mode"] == "single"][0]
        assert single["eyes"][0]["role"] == "P2"
    report = {"status": "SELFTEST_OK", "tests": 7, "synthetic_only": True,
              "checked_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "annotation_pipeline_selftest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--status", action="store_true", help="only report annotation availability")
    ap.add_argument("--input", action="append", type=Path, default=[])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--split-seed", type=int, default=20261229)
    ap.add_argument("--val-images", default="", help="comma-separated file names")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    inputs = list(args.input) or find_annotation_inputs()
    if not inputs:
        inputs = [R2 / "dataset" / "a7r3a_annotations_r2.json",
                  R2 / "dataset" / "a7r3a_annotations_r2.csv",
                  R3 / "dataset" / "a7r3a_annotations_r3.json",
                  R3 / "dataset" / "a7r3a_annotations_r3.csv"]
    existing = [p for p in inputs if p.exists()]
    if not existing:
        write_status(inputs, [], status="ANNOTATIONS_MISSING",
                     note="未发现非空 A7R3A 标注 JSON/CSV；已交付管道，未将自标数据用于训练/选模。")
        return 0 if (args.status or args.allow_missing) else 2
    rows, sources = load_annotations(existing)
    if not rows:
        write_status(inputs, [], status="ANNOTATIONS_EMPTY",
                     note="标注文件存在但没有非空 P1/P2 坐标；未触发训练/选模。")
        return 0 if (args.status or args.allow_missing) else 2
    val_images = [s.strip() for s in args.val_images.split(",") if s.strip()]
    conv = split_and_write(rows, args.out_dir, val_fraction=args.val_fraction, split_seed=args.split_seed,
                           val_images=val_images)
    write_status(inputs, rows, status="ANNOTATIONS_READY", note="已转换并写出同域 train/val manifest。",
                 extra={"sources": sources, "conversion": conv})
    print(json.dumps(conv, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
