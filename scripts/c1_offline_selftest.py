#!/usr/bin/env python3
"""Offline consistency checks for aed_sync9 layout, parser, candidates, and reports."""
from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\Agent")
C1 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
SCRIPTS = C1 / "scripts"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def make_meta(info, param, q, ring_in_entries, ring_out_entries):
    w = [0] * 1314
    w[0:8] = info
    w[8:22] = param
    w[22:34] = [x & 0xFFFFFFFF for x in q]
    for slot, e in ring_in_entries:
        off = 34 + slot * 20
        w[off:off + 20] = e
    for slot, e in ring_out_entries:
        off = 674 + slot * 20
        w[off:off + 20] = e
    return struct.pack("<1314I", *w)


def main() -> int:
    checks = {}
    # 1) C constants and generated reader layout
    c_src = (C1 / "cap_src" / "aed_sync9.c").read_text(encoding="utf-8")
    for name, pat, want in (
        ("MAX_W", r"#define MAX_W\s+(\d+)u", 320),
        ("MAX_H", r"#define MAX_H\s+(\d+)u", 213),
        ("RING_N", r"#define RING_N\s+(\d+)u", 32),
        ("RING_STRIDE", r"#define RING_STRIDE\s+(\d+)u", 20),
    ):
        got = int(re.search(pat, c_src).group(1))
        checks[f"c_{name}"] = {"got": got, "want": want, "ok": got == want}
    gen_src = (C1 / "cap_src" / "mk_r9_tools.py").read_text(encoding="utf-8")
    checks["reader_meta_words_1314"] = "META_WORDS   1314u" in gen_src
    checks["reader_frame_chunks_5"] = "FRAME_CHUNKS 5u" in gen_src
    # 32*20*2 rings + 8+14+12 header words = 1314
    checks["meta_layout_sum"] = 8 + 14 + 12 + 32 * 20 + 32 * 20 == 1314
    checks["frame_max_bytes"] = 320 * 213 * 2 == 136320
    checks["frame_chunks_cover_max"] = (136320 - 4 * 32768) == 5248

    # 2) Synthetic same-job capture -> parser
    with tempfile.TemporaryDirectory(dir=C1, prefix="offline_selftest_") as td:
        td = Path(td)
        info = [2, 123, 124, 0x777, 0x777, 640 * 213, 640, 320 | (213 << 16)]
        param = [0x1111, 0x24554a00, 320 | (213 << 16), 640,
                 0x244bea00, 320 | (213 << 16), 640,
                 0x244bea00, 320 | (213 << 16), 640,
                 (64 | (96 << 16)), (64 | (32 << 16)), 0, 0x777]
        q = [1, int(round(0.9996645 * 65536)), int(80.5 * 65536), int(70.25 * 65536),
             int(40 * 65536), int(30 * 65536), 0, 0, int(0.25 * 65536), 0, 0, 0x777]
        ring_in = [[0] * 20]
        ring_in[0][0] = 123
        ring_in[0][1:15] = param
        ring_in[0][15] = 124
        ring_in[0][16] = 2
        ring_out = [[0] * 20]
        ring_out[0][0] = 124
        ring_out[0][1] = 124
        ring_out[0][2] = 0x68888700
        ring_out[0][3:15] = [x & 0xFFFFFFFF for x in q]
        ring_out[0][15] = 3
        ring_out[0][16] = 2
        meta = make_meta(info, param, q, [(0, ring_in[0])], [(0, ring_out[0])])
        Y = (np.arange(213 * 320, dtype=np.uint32).reshape(213, 320) % 256).astype(np.uint8)
        raw = bytearray(640 * 213)
        for y in range(213):
            row = bytearray(640)
            row[1::2] = Y[y].tobytes()
            raw[y * 640:(y + 1) * 640] = row
        (td / "r9_meta.bin").write_bytes(meta)
        (td / "r9_frame.bin").write_bytes(bytes(raw) + b"\0" * (136320 - len(raw)))
        r = subprocess.run([sys.executable, str(SCRIPTS / "r9_parse_capture.py"),
                            "--meta", str(td / "r9_meta.bin"), "--frame", str(td / "r9_frame.bin"),
                            "--out-json", str(td / "capture_parsed.json")],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:]); print(r.stderr[-2000:])
            raise SystemExit("synthetic parser failed")
        parsed = json.loads((td / "capture_parsed.json").read_text(encoding="utf-8"))
        checks["synthetic_parse_status_ok"] = parsed["status"] == "OK"
        checks["synthetic_same_job_tag_match"] = parsed["cap_info"]["same_job_tag_match"] is True
        checks["synthetic_q_score"] = abs(parsed["q"]["score"] - 0.9996645) < 1e-6
        checks["synthetic_ring_angles"] = (
            len(parsed["ring_out"]) == 1 and abs(parsed["ring_out"][0]["angles_deg"][0] - 0.25) < 1e-9
        )
        checks["synthetic_roi_shape"] = parsed.get("roi_y_shape") == [32, 64]
        checks["synthetic_frame_136320"] = parsed["frame"]["bytes"] == 136320

    # 3) Candidate artifacts and independent CLI verify
    for tag, md5_want, sha_want in (
        ("bird_eye_stage74_c1_full_ep12", "b2d8b610d93e7c69cfa83e1bd9406e3f",
         "124E5DCA0B7692377CBB5BAD348C71D4BD67C1B7D36D2BC99394CF8DAF9E566D"),
        ("bird_eye_stage74_c1_marker", "6be9a172339c4bd60655d69de8a5d4fa",
         "FFA647F5B19CCEF2DF93F8EE2C00E9F19D61CDD2E8AABD3ABDA2924B710BAFEF"),
    ):
        binp = C1 / "candidates" / f"{tag}.bin"
        hdata = hashlib.md5(binp.read_bytes()).hexdigest()
        v = json.loads((C1 / "candidates" / f"{tag}_cli_verify.json").read_text(encoding="utf-8"))
        checks[f"{tag}_bin"] = {
            "size": binp.stat().st_size, "md5": hdata, "sha256": sha256_file(binp),
            "md5_ok": hdata == md5_want, "sha_ok": sha256_file(binp) == sha_want,
            "cli_verify_ok": v.get("ok") is True, "errors": v.get("errors"),
            "size_ok": binp.stat().st_size == 1080708,
        }
    # 4) Required reports exist and summary coordinate metrics match
    summary = json.loads((C1 / "reports" / "c1_summary.json").read_text(encoding="utf-8"))
    checks["report_C0_shift"] = abs(summary["same_domain_val"]["C0_shift_plus8192_historical_parity"]["mean_grid_px"] - 3.833195943336805) < 1e-9
    checks["report_C1_bin"] = abs(summary["same_domain_val"]["C1_full_ep12_bin"]["all_eyes"]["mean_grid_px"] - 3.0435309751531565) < 1e-9
    checks["report_marker_constant"] = abs(summary["marker"]["pc_score_min"] - 0.9996645450592041) < 1e-9
    all_ok = True
    for k, v in checks.items():
        ok = v.get("ok") if isinstance(v, dict) else (v if isinstance(v, bool) else True)
        if isinstance(v, dict) and "md5_ok" in v:
            ok = v["md5_ok"] and v["sha_ok"] and v["cli_verify_ok"] and v["size_ok"]
        if not ok:
            all_ok = False
    payload = {"status": "OK" if all_ok else "FAIL", "all_ok": all_ok, "checks": checks}
    out = C1 / "reports" / "c1_offline_selftest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "all_ok": all_ok,
                      "failed": [k for k, v in checks.items()
                                 if (isinstance(v, dict) and v.get("ok") is False) or v is False],
                      "out": str(out)}, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
