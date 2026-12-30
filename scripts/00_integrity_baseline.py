#!/usr/bin/env python3
"""Record SHA-256/MD5 of all R3 read-only inputs before work (R1/R2/factory/camera)."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(r"E:\Agent")
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R1 = ROOT / "backbone_work" / "bird_eye_train_20261229"
WEIGHTS = ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"
ORIGINAL_BIN = ROOT / "a7r3a-research" / "n15_extracted" / "sabin" / "sa_aed.bin"


def file_rec(p: Path) -> dict:
    h = hashlib.sha256(); m = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk); m.update(chunk)
    return {"path": str(p), "size": p.stat().st_size, "sha256": h.hexdigest().upper(), "md5": m.hexdigest()}


def main() -> int:
    paths: set[Path] = set()
    singles = [
        ROOT / "backbone_work" / "sa_aed_pc_model_stage74.py",
        ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_pc_proto.py",
        WEIGHTS / "manifest.json", ORIGINAL_BIN,
        ROOT / "a7r3a-research" / "af-next" / "native-aed-20261225" / "specs" / "records_v12.json",
        ROOT / "a7r3a-research" / "af-next" / "native-aed-20261225" / "aed_native" / "layout.py",
        ROOT / "A7R3A-鸟眼候选R1-真机验证记录-20261229.md",
        ROOT / "A7R3A-鸟眼候选R2-真机验证记录-20261229.md",
        ROOT / "DeepSeek新会话任务书-A7R3A-鸟眼重训-第2轮-20261229.md",
        ROOT / "DeepSeek新会话任务书-A7R3A-鸟眼重训-第3轮-20261229.md",
        ROOT / "af-train-data" / "cub200_part" / "dataset" / "cub_eye_train_all.csv",
        ROOT / "af-train-data" / "cub200_part" / "dataset" / "cub_eye_val_all.csv",
        ROOT / "af-train-data" / "cub200_part" / "annotations" / "part_locs.txt",
        ROOT / "af-train-data" / "cub200_part" / "annotations" / "images.txt",
        ROOT / "af-train-data" / "native-aed-20261225" / "dataset" / "local_all56.csv",
        ROOT / "af-train-data" / "native-aed-20261225" / "dataset" / "neg_train.csv",
        ROOT / "af-train-data" / "native-aed-20261225" / "dataset" / "neg_val.csv",
        R2 / "candidates" / "bird_eye_stage74_r2.bin",
        R2 / "work" / "r2b_calib_export" / "r2b_calib_best.bin",
    ]
    for p in singles:
        if p.exists():
            paths.add(p)
    # All factory weight files.
    for p in WEIGHTS.rglob("*"):
        if p.is_file():
            paths.add(p)
    # All R1 and R2 workspace files (excluding caches).
    for base in (R1, R2):
        for p in base.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                paths.add(p)
    # Camera snapshots (main + diag) and aux preview frames.
    for d in sorted((ROOT / "backbone_work" / "a7r3a_v5").iterdir()):
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file():
                    paths.add(p)
    aux_dir = ROOT / "a7r3a-photos"
    if aux_dir.exists():
        for p in aux_dir.iterdir():
            if p.is_file():
                paths.add(p)
    # Source bird JPGs (R2 17 + R3 candidate expansion 19).
    for dname in ("2026.12.6 鸟 JPG", "2026.11.15 JPG 鸟"):
        d = ROOT.parent / "A7R3A" / dname
        if d.exists():
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    paths.add(p)
    sorted_paths = sorted(str(p) for p in paths)
    with ThreadPoolExecutor(max_workers=12) as ex:
        recs = list(ex.map(lambda s: file_rec(Path(s)), sorted_paths))
    records = {r["path"]: r for r in recs}
    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "R1 + R2 workspaces (non-__pycache__), factory weights, original bin/proto/Stage74, camera snapshots, aux frames, CUB/local manifests, source bird JPGs",
        "r3_workspace": str(R3),
        "file_count": len(records),
        "r1_file_count": sum(1 for p in records if p.startswith(str(R1))),
        "r2_file_count": sum(1 for p in records if p.startswith(str(R2))),
        "files": records,
    }
    out = R3 / "reports" / "integrity_before.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("file_count", "r1_file_count", "r2_file_count")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
