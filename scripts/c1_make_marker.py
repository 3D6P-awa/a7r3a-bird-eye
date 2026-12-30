#!/usr/bin/env python3
"""Build a load-confirmation marker candidate from the exported C1 candidate.

Score head marker:
  op29 (score weight [1,100]) = all zero
  op30 (score bias  [4])     = [32767, 0, 0, 0]
Then acc29 = 32767*64 for every input, so score = sigmoid(8.0) ~= 0.99966
regardless of the 64x64 input. All other C1 ops stay identical.

Uses the strict R3 packer and verifies protected bytes/padding. PC-only.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\Agent")
C1 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
SCRIPTS = C1 / "scripts"
sys.path.insert(0, str(SCRIPTS))
import r3_pack as pk  # noqa: E402

WEIGHTS_DIR = ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"
ORIGINAL_BIN = ROOT / "a7r3a-research" / "n15_extracted" / "sabin" / "sa_aed.bin"


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    src_tag = "bird_eye_stage74_c1_full_ep12"
    dst_tag = "bird_eye_stage74_c1_marker"
    cand_dir = C1 / "candidates"
    src_bin = cand_dir / f"{src_tag}.bin"
    src_npz = cand_dir / f"{src_tag}_weights_int16.npz"
    src_manifest = json.loads((cand_dir / f"{src_tag}_manifest.json").read_text(encoding="utf-8"))
    writable_keys = [tuple(k) for k in src_manifest["writable_keys"]]
    ops = {}
    for k, v in np.load(src_npz, allow_pickle=False).items():
        # keys are n{ni}_op{oi:02d}
        ni_s, oi_s = k[1:].split("_op")
        ops[(int(ni_s), int(oi_s))] = np.ascontiguousarray(v.astype(np.int16))
    assert ops[(6, 29)].size == 100 and ops[(6, 30)].size == 4
    old_b30 = ops[(6, 30)].copy()
    ops[(6, 29)] = np.zeros_like(ops[(6, 29)])
    new_b30 = np.zeros_like(ops[(6, 30)])
    new_b30[0] = 32767
    ops[(6, 30)] = new_b30

    selected = pk.select_ops(ops, writable_keys)
    packed = pk.pack_ops(selected, writable_keys, template_path=ORIGINAL_BIN)
    bin_path = cand_dir / f"{dst_tag}.bin"
    bin_path.write_bytes(bytes(packed))
    verify = pk.verify_candidate(bin_path, writable_keys, expected_ops=selected, template_path=ORIGINAL_BIN)
    if not verify.get("ok"):
        raise RuntimeError(f"verify failed: {verify}")
    if verify.get("changed_bytes_outside_writable_records") != 0 or verify.get("padding_ok") is not True:
        raise RuntimeError("protected byte/padding invariant failed")
    if bin_path.stat().st_size != 1_080_708:
        raise RuntimeError("bad candidate size")

    # Candidate weights directory (all 95 ops, C1 with marked score head).
    cand_wdir = C1 / "work" / f"{dst_tag}_weights"
    if cand_wdir.exists():
        shutil.rmtree(cand_wdir)
    shutil.copytree(WEIGHTS_DIR, cand_wdir)
    manifest = json.loads((WEIGHTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    changed = []
    for ni in range(8):
        stage = next(s for s in manifest["stages"] if int(s["nested_index"]) == ni)
        for oi, op in enumerate(stage["ops"]):
            raw = ops[(ni, oi)].astype("<i2", copy=False).tobytes()
            dest = cand_wdir / op["file"]
            if dest.read_bytes() != raw:
                dest.write_bytes(raw)
                changed.append({"ni": ni, "oi": oi, "file": op["file"]})

    npz_path = cand_dir / f"{dst_tag}_weights_int16.npz"
    with npz_path.open("wb") as f:
        np.savez_compressed(f, **{f"n{ni}_op{oi:02d}": ops[(ni, oi)] for ni in range(8) for oi in range(len(ops)) if (ni, oi) in ops})

    payload = {
        "status": "PC_MARKER_CANDIDATE_NOT_HARDWARE_VERIFIED",
        "tag": dst_tag,
        "source_tag": src_tag,
        "source_bin": str(src_bin),
        "source_bin_md5": md5_file(src_bin),
        "bin": str(bin_path),
        "bin_size": bin_path.stat().st_size,
        "bin_md5": md5_file(bin_path),
        "bin_sha256": sha256_file(bin_path),
        "marker": {
            "op29_score_weight": "all zero (raw shape [100])",
            "op30_score_bias_before": [int(x) for x in old_b30],
            "op30_score_bias_after": [int(x) for x in new_b30],
            "logic": "acc29 = hidden@0 + 32767*64 = 2097088; acc29/262144 = 8.0; score = sigmoid(8.0) ~= 0.99966465 for any input",
        },
        "candidate_weights_dir": str(cand_wdir),
        "npz": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
        "changed_ops_vs_factory": len(changed),
        "changed_ops": changed,
        "verify": verify,
        "original_bin_sha256": sha256_file(ORIGINAL_BIN),
        "original_bin_md5": md5_file(ORIGINAL_BIN),
    }
    manifest_path = cand_dir / f"{dst_tag}_manifest.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    wk_path = cand_dir / f"{dst_tag}_writable_keys.json"
    wk_path.write_text(json.dumps({"writable_keys": [list(k) for k in writable_keys]}, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": payload["status"], "bin": str(bin_path), "size": payload["bin_size"],
        "md5": payload["bin_md5"], "sha256": payload["bin_sha256"],
        "op30_before": [int(x) for x in old_b30], "op30_after": [int(x) for x in new_b30],
        "changed_ops_vs_factory": len(changed), "verify_ok": verify.get("ok"),
        "candidate_weights_dir": str(cand_wdir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
