#!/usr/bin/env python3
"""Consolidate strict bin verification + Stage74 parity checks for an R3 candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(r"E:\Agent")
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
SCRIPTS = R3 / "scripts"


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
    ap.add_argument("--tag", default="bird_eye_stage74_r3")
    ap.add_argument("--bin", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--writable-keys", type=Path, default=None)
    ap.add_argument("--parity-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=R3 / "reports" / "final_verification.json")
    args = ap.parse_args()
    tag = args.tag
    bin_path = args.bin or (R3 / "candidates" / f"{tag}.bin")
    manifest_path = args.manifest or (R3 / "candidates" / f"{tag}_manifest.json")
    wk_path = args.writable_keys or (R3 / "candidates" / f"{tag}_writable_keys.json")
    parity_path = args.parity_json or (R3 / "reports" / "candidate_parity_r3.json")
    if not parity_path.exists():
        # Default final eval prefix is 'r3'; allow explicit candidate prefix fallback.
        cands = sorted((R3 / "reports").glob("candidate_parity_*.json"))
        if cands:
            parity_path = cands[0]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parity = json.loads(parity_path.read_text(encoding="utf-8")) if parity_path.exists() else None
    cli_json = R3 / "candidates" / f"{tag}_cli_verify.json"
    cli = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS / "r3_pack.py"), "--verify",
         "--candidate", str(bin_path), "--writable-from", str(wk_path),
         "--json-out", str(cli_json)], capture_output=True, text=True)
    cli_report = json.loads(cli_json.read_text(encoding="utf-8")) if cli_json.exists() else {}
    checks = {
        "size_1080708": bin_path.stat().st_size == 1_080_708,
        "md5_matches_manifest": md5_file(bin_path) == manifest.get("bin_md5"),
        "sha256_matches_manifest": sha256_file(bin_path) == manifest.get("bin_sha256"),
        "manifest_verify_ok": bool(manifest.get("verify", {}).get("ok")),
        "changed_outside_writable_zero": manifest.get("verify", {}).get("changed_bytes_outside_writable_records") == 0,
        "padding_ok": manifest.get("verify", {}).get("padding_ok") is True,
        "padding_changed_lanes_zero": manifest.get("verify", {}).get("padding_changed_lanes", manifest.get("verify", {}).get("padding_lanes_changed", 0)) in (0, None),
        "int16_overflow_zero": manifest.get("quantization_checks", {}).get("int16_overflow_total") == 0,
        "baseline_roundtrip_ok": manifest.get("baseline_roundtrip_ok") is True,
        "factory_files_byte_equal": manifest.get("factory_files_byte_equal") == 95,
        "cli_verify_returncode_0": cli.returncode == 0,
        "cli_verify_ok": bool(cli_report.get("ok")),
        "parity_present": parity is not None,
    }
    if parity is not None:
        for k in ("max_p_raw_abs_diff", "max_p3_raw_abs_diff", "max_angle_raw_abs_diff",
                  "max_score_exact_abs_diff", "max_acc29_abs_diff", "max_hidden100_abs_diff"):
            checks[f"parity_zero::{k}"] = abs(float(parity.get(k, 1.0))) == 0.0
    trainable_mode = manifest.get("trainable_mode")
    trainable_keys = manifest.get("trainable_keys", [])
    writable_keys = manifest.get("writable_keys", [])
    checks["trainable_count_expected"] = (len(trainable_keys) == 72 if trainable_mode == "all_n0n6"
                                           else len(trainable_keys) == 38 if trainable_mode == "n4n5_n6"
                                           else len(trainable_keys) > 0)
    checks["writable_includes_six_zero_angles"] = len(writable_keys) == len(trainable_keys) + 6
    ok = all(bool(v) for v in checks.values())
    payload = {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tag": tag, "ok": ok, "checks": checks,
        "bin": str(bin_path), "size": bin_path.stat().st_size,
        "md5": md5_file(bin_path), "sha256": sha256_file(bin_path),
        "trainable_mode": trainable_mode, "trainable_count": len(trainable_keys),
        "writable_count": len(writable_keys),
        "changed_ops_total_95": manifest.get("changed_ops_total_95"),
        "int16_overflow_total": manifest.get("quantization_checks", {}).get("int16_overflow_total"),
        "manifest_verify": {k: manifest.get("verify", {}).get(k) for k in
                            ("ok", "size", "changed_bytes_outside_writable_records", "padding_ok",
                             "padding_changed_lanes", "expected_mismatch_keys")},
        "cli_verify": {k: cli_report.get(k) for k in
                       ("ok", "size", "changed_bytes_outside_writable_records", "padding_ok", "errors")},
        "cli_returncode": cli.returncode, "cli_stderr_tail": cli.stderr[-500:],
        "parity_file": str(parity_path) if parity else None,
        "parity": {k: parity.get(k) for k in
                   ("rows_checked", "max_p_raw_abs_diff", "max_p3_raw_abs_diff", "max_angle_raw_abs_diff",
                    "max_score_exact_abs_diff", "max_acc29_abs_diff", "max_hidden100_abs_diff")} if parity else None,
    }
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": ok, "tag": tag, "size": payload["size"], "md5": payload["md5"],
                      "trainable_mode": trainable_mode, "trainable_count": len(trainable_keys),
                      "writable_count": len(writable_keys), "failed": [k for k, v in checks.items() if not v]},
                     ensure_ascii=False))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
