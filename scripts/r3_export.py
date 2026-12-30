#!/usr/bin/env python3
"""Export an R3 QAT checkpoint to int16 weights + strictly verified candidate bin.

Uses the R3 copy of the strict packer (`r3_pack.py`) supporting arbitrary
N0-N6 op records (including the 72-op all_n0n6 mode) while keeping every
protected byte identical to the factory sa_aed.bin.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
SCRIPTS = R3 / "scripts"
WEIGHTS_DIR = ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"
ORIGINAL_BIN = ROOT / "a7r3a-research" / "n15_extracted" / "sabin" / "sa_aed.bin"

sys.path.insert(0, str(SCRIPTS))
import r3_pack as pk  # noqa: E402
import r3_stage74 as st  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best_combo.pt")
    ap.add_argument("--out-dir", type=Path, default=R3 / "candidates")
    ap.add_argument("--tag", default="bird_eye_stage74_r3")
    ap.add_argument("--zero-angles", action="store_true", default=True)
    ap.add_argument("--keep-factory-angles", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.run_dir) / args.checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trainable_mode = ckpt.get("trainable_mode") or ckpt.get("args", {}).get("trainable", "n4n5_n6")
    print(f"loaded checkpoint {ckpt_path} epoch={ckpt.get('epoch')} mode={trainable_mode}", flush=True)

    zero_angles = not args.keep_factory_angles
    model = st.build_model(WEIGHTS_DIR, trainable_mode=trainable_mode, device="cpu", zero_angles=zero_angles)
    named = dict(model.named_parameters())
    loaded = 0
    for name, val in ckpt["params"].items():
        if name not in named:
            raise KeyError(f"checkpoint parameter {name} not in model")
        with torch.no_grad():
            named[name].copy_(val.float())
        loaded += 1
    print(f"loaded {loaded}/{len(ckpt['params'])} params; trainable={len(model.trainable_ops)} angle_zero={zero_angles}", flush=True)

    # ---------------- quantization checks ----------------
    qc = []
    total_overflow = 0
    total_rounding_max = 0.0
    checked_keys = sorted(set(model.trainable_ops) | (st.ANGLE_OPS if zero_angles else set()))
    ckpt_names = set(ckpt["params"].keys())
    for key in checked_keys:
        ni, oi = key
        name = f"w_{ni}_{oi}"
        p = model.param_refs[key]
        raw = p.detach().to(torch.float64).numpy() * 4096.0
        overflow = int(np.sum((raw > 32767.0) | (raw < -32768.0)))
        total_overflow += overflow
        rd = float(np.max(np.abs(raw - np.rint(raw)))) if raw.size else 0.0
        total_rounding_max = max(total_rounding_max, rd)
        qc.append({
            "op": [ni, oi], "name": name, "shape": list(raw.shape),
            "raw_min": float(raw.min()), "raw_max": float(raw.max()),
            "int16_overflow_count": overflow, "rounding_max_abs": rd,
            "trained": name in ckpt_names, "zeroed_angle": (ni, oi) in st.ANGLE_OPS,
            "untouched_op24": (ni, oi) in st.DROPPED_OPS,
        })
    print(f"int16 overflow total={total_overflow} rounding_max_abs={total_rounding_max:.6f}", flush=True)
    if total_overflow:
        raise RuntimeError(f"int16 overflow in exported parameters: {total_overflow}")

    # ---------------- export raw op arrays ----------------
    export_arrays = model.export_int16_stage74_arrays()  # {ni: [flat raw int16]} all 95
    writable_keys = set(model.trainable_ops) | (st.ANGLE_OPS if zero_angles else set())

    # Verify frozen factory files still equal template raw bytes and can only change writable ops.
    tmpl_blob = ORIGINAL_BIN.read_bytes()
    tmpl_ops = pk.extract_raw_ops(tmpl_blob)
    manifest = json.loads((WEIGHTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    changed_raw = []
    for ni in range(8):
        ops = next(s["ops"] for s in manifest["stages"] if int(s["nested_index"]) == ni)
        for oi, op in enumerate(ops):
            raw = export_arrays[ni][oi].astype("<i2", copy=False)
            if raw.size * 2 != int(op["expected_bytes"]):
                raise AssertionError(f"N{ni} op{oi} bytes {raw.size*2} != expected {op['expected_bytes']}")
            orig = np.frombuffer((WEIGHTS_DIR / op["file"]).read_bytes(), dtype="<i2")
            if not np.array_equal(raw, orig):
                if (ni, oi) not in writable_keys:
                    raise RuntimeError(f"non-writable op changed in export: N{ni} op{oi}")
                changed_raw.append({"ni": ni, "oi": oi, "file": op["file"]})
    print(f"changed raw ops vs factory: {len(changed_raw)}", flush=True)

    # ---------------- pack + verify ----------------
    selected_ops = pk.select_ops(export_arrays, writable_keys)
    packed = pk.pack_ops(selected_ops, writable_keys, template_path=ORIGINAL_BIN)
    bin_path = out_dir / f"{args.tag}.bin"
    bin_path.write_bytes(bytes(packed))
    pack_rep = packed.report
    verify_rep = pk.verify_candidate(bin_path, writable_keys, expected_ops=selected_ops, template_path=ORIGINAL_BIN)
    if not verify_rep.get("ok"):
        raise RuntimeError(f"R2 strict verify failed: {verify_rep}")
    if verify_rep.get("changed_bytes_outside_writable_records") != 0:
        raise RuntimeError("protected bytes changed outside writable records")
    if verify_rep.get("padding_ok") is not True:
        raise RuntimeError(f"padding check failed: {verify_rep}")
    if int(bin_path.stat().st_size) != 1_080_708:
        raise RuntimeError("candidate size != 1,080,708")
    print("r2_pack verify summary:", json.dumps({k: verify_rep.get(k) for k in (
        "ok", "size", "md5", "sha256", "changed_byte_count",
        "changed_bytes_outside_writable_records", "padding_ok", "expected_mismatch_keys")}, ensure_ascii=False), flush=True)

    # ---------------- candidate weights directory for reference/PyTorch parity ----------------
    cand_wdir = R3 / "work" / f"{args.tag}_weights"
    if cand_wdir.exists():
        shutil.rmtree(cand_wdir)
    shutil.copytree(WEIGHTS_DIR, cand_wdir)
    changed_ops_files = []
    for ni in range(8):
        ops = next(s["ops"] for s in manifest["stages"] if int(s["nested_index"]) == ni)
        for oi, op in enumerate(ops):
            raw = export_arrays[ni][oi].astype("<i2", copy=False).tobytes()
            dest = cand_wdir / op["file"]
            orig = dest.read_bytes()
            if raw != orig:
                changed_ops_files.append({"ni": ni, "oi": oi, "file": op["file"]})
                dest.write_bytes(raw)
    # Also update candidate manifest? Keep factory manifest unchanged; candidate weights dir only replaces op files.
    print(f"candidate weight files changed: {len(changed_ops_files)}", flush=True)

    # ---------------- NPZ of all 95 raw int16 ops ----------------
    npz_path = out_dir / f"{args.tag}_weights_int16.npz"
    npz_arrays = {}
    for ni in range(8):
        for oi, raw in enumerate(export_arrays[ni]):
            npz_arrays[f"n{ni}_op{oi:02d}"] = np.ascontiguousarray(raw.astype(np.int16))
    with npz_path.open("wb") as f:
        np.savez_compressed(f, **npz_arrays)
    print(f"wrote {npz_path}", flush=True)

    # Verify original files untouched.
    orig_sha = sha256_file(ORIGINAL_BIN)
    if orig_sha != "A3E0D18DEA450B1FAF49ACE7CBA0BA1EB1CD3F118B88D21E076438B584A2E93D":
        raise RuntimeError("original sa_aed.bin hash changed")
    # Verify baseline packer sanity.
    base_check = pk.baseline_roundtrip_check()
    if not base_check.get("ok"):
        raise RuntimeError(f"baseline roundtrip failed: {base_check}")

    # ---------------- manifest ----------------
    ckpt_meta = {k: v for k, v in ckpt.items() if k != "params"}
    cand_manifest = {
        "status": "PC_QAT_CANDIDATE_ROUND3_NOT_HARDWARE_VERIFIED",
        "tag": args.tag,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "trainable_mode": trainable_mode,
        "trainable_keys": [[k[0], k[1]] for k in sorted(model.trainable_ops)],
        "zero_angles": bool(zero_angles),
        "angle_ops_policy": "zeroed neutral (all six N6 angle-head tensors written zero)" if zero_angles else "factory angle heads kept",
        "writable_keys": [[k[0], k[1]] for k in sorted(writable_keys)],
        "writable_key_count": len(writable_keys),
        "npz": str(npz_path), "npz_sha256": sha256_file(npz_path),
        "bin": str(bin_path), "bin_size": bin_path.stat().st_size,
        "bin_md5": md5_file(bin_path), "bin_sha256": sha256_file(bin_path),
        "original_bin_sha256": orig_sha,
        "original_bin_md5": md5_file(ORIGINAL_BIN),
        "pack": pack_rep,
        "verify": verify_rep,
        "changed_ops_total_95": len(changed_ops_files),
        "changed_ops": changed_ops_files,
        "trained_tensors": sorted(ckpt_names),
        "quantization_checks": {
            "int16_overflow_total": total_overflow,
            "rounding_max_abs": total_rounding_max,
            "per_tensor": qc,
        },
        "candidate_weights_dir": str(cand_wdir),
        "candidate_weights_dir_note": "all 95 op weight files; only changed_ops differ from factory; manifest.json kept as factory reference",
        "baseline_roundtrip_ok": base_check["ok"],
        "factory_files_byte_equal": base_check["factory_files_byte_equal"],
        "head_mapping_note": "Stage74 head layout unchanged: op22 -> P1/P2 (R2: P1=screen-left, P2=screen-right), op26 -> P3 (beak hypothesis), op29 -> score, op31/33/35 -> aux0/1/2 (zeroed in this candidate).",
        "r3_pack_selftest": str(R3 / "reports" / "r3_pack_selftest.json"),
        "checkpoint_metadata": ckpt_meta,
    }
    manifest_path = out_dir / f"{args.tag}_manifest.json"
    manifest_path.write_text(json.dumps(cand_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Standalone writable-key spec for r2_pack.py CLI (avoids ambiguity between
    # trainable_mode and the extra zeroed angle records in the full manifest).
    wk_path = out_dir / f"{args.tag}_writable_keys.json"
    wk_path.write_text(json.dumps({"writable_keys": cand_manifest["writable_keys"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}", flush=True)
    print(f"wrote {wk_path}", flush=True)
    print(json.dumps({"bin": str(bin_path), "size": bin_path.stat().st_size, "md5": cand_manifest["bin_md5"], "sha256": cand_manifest["bin_sha256"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
