#!/usr/bin/env python3
"""Parse the raw r9_meta.bin / r9_frame.bin fetched from /dev/mem."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

# Repo-local layout: repo root is the C1 working directory.
C1 = Path(__file__).resolve().parent.parent


def u32_words(path: Path) -> list[int]:
    b = Path(path).read_bytes()
    if len(b) < 1314 * 4:
        raise ValueError(f"meta too short: {len(b)} < {1314 * 4}")
    return list(struct.unpack("<1314I", b[:1314 * 4]))


def decode_param(p: list[int]) -> dict:
    raw = struct.pack("<14I", *p)
    w0, h0, s0 = struct.unpack_from("<HHH", raw, 0x08)
    w1, h1, s1 = struct.unpack_from("<HHH", raw, 0x14)
    w2, h2, s2 = struct.unpack_from("<HHH", raw, 0x20)
    cx, cy, rw, rh = struct.unpack_from("<HHHH", raw, 0x28)
    return {
        "raw_u32": [f"0x{x:08x}" for x in p],
        "p0_u": f"0x{p[0]:08x}",
        "exec_id": int(p[13]),
        "exec_id_hex": f"0x{p[13]:08x}",
        "b0": {"pa": f"0x{p[1]:08x}", "w": int(w0), "h": int(h0), "stride": int(s0)},
        "b1": {"pa": f"0x{p[4]:08x}", "w": int(w1), "h": int(h1), "stride": int(s1)},
        "b2": {"pa": f"0x{p[7]:08x}", "w": int(w2), "h": int(h2), "stride": int(s2)},
        "roi": {"cx": int(cx), "cy": int(cy), "rw": int(rw), "rh": int(rh),
                "top_left_x": int(cx - rw // 2), "top_left_y": int(cy - rh // 2)},
    }


def decode_q(words: list[int]) -> dict:
    q_s = list(struct.unpack("<12i", struct.pack("<12I", *words)))
    return {
        "raw_u32": [f"0x{x:08x}" for x in words],
        "raw_i32": q_s,
        "valid": q_s[0] & 0xff,
        "score_q16": q_s[1],
        "score": q_s[1] / 65536.0,
        "points_q16": q_s[2:8],
        "points_px": [v / 65536.0 for v in q_s[2:8]],
        "angles_q16": q_s[8:11],
        "angles_deg": [v / 65536.0 for v in q_s[8:11]],
        "tag": q_s[11],
    }


def extract_y(frame_bytes: bytes, stride: int, w: int, h: int) -> np.ndarray:
    Y = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        row = frame_bytes[y * stride:y * stride + w * 2]
        if len(row) < w * 2:
            break
        Y[y] = np.frombuffer(row, dtype=np.uint8)[1::2]
    return Y


def roi_y_crop(Y: np.ndarray, roi: dict) -> np.ndarray:
    h, w = Y.shape
    gx = np.clip(np.arange(roi["top_left_x"], roi["top_left_x"] + roi["rw"], dtype=np.int64), 0, w - 1)
    gy = np.clip(np.arange(roi["top_left_y"], roi["top_left_y"] + roi["rh"], dtype=np.int64), 0, h - 1)
    return np.ascontiguousarray(Y[np.ix_(gy, gx)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, default=C1 / "r9_capture" / "r9_meta.bin")
    ap.add_argument("--frame", type=Path, default=C1 / "r9_capture" / "r9_frame.bin")
    ap.add_argument("--out-json", type=Path, default=C1 / "r9_capture" / "capture_parsed.json")
    args = ap.parse_args()
    w = u32_words(args.meta)
    cap_info = w[0:8]
    cap_param = w[8:22]
    cap_q = w[22:34]
    ring_in = np.asarray(w[34:674], dtype=np.uint32).reshape(32, 20)
    ring_out = np.asarray(w[674:1314], dtype=np.uint32).reshape(32, 20)

    info = {
        "state": int(cap_info[0]),
        "in_seq": int(cap_info[1]),
        "out_seq": int(cap_info[2]),
        "in_tag": int(cap_info[3]),
        "out_tag": int(cap_info[4]),
        "frame_len": int(cap_info[5]),
        "frame_stride": int(cap_info[6]),
        "frame_dims_word": f"0x{cap_info[7]:08x}",
        "same_job_tag_match": bool(cap_info[3] == cap_info[4]),
    }
    param = decode_param(cap_param)
    q = decode_q(cap_q) if info["state"] == 2 else None

    ins, outs = [], []
    for i in range(32):
        e = [int(x) for x in ring_in[i]]
        if e[0] == 0 and all(x == 0 for x in e[1:]):
            continue
        ins.append({
            "slot": i, "seq": e[0], "exec_id": e[14], "exec_id_hex": f"0x{e[14]:08x}",
            "cxcy": f"0x{e[11]:08x}", "rwrh": f"0x{e[12]:08x}",
            "b0pa": f"0x{e[2]:08x}", "b0dims": f"0x{e[3]:08x}",
            "out_hits_at_in": e[15], "arm": e[16],
            "param_raw": [f"0x{x:08x}" for x in e[1:15]],
        })
    for i in range(32):
        e = [int(x) for x in ring_out[i]]
        if e[2] == 0 and all(x == 0 for x in e[3:15]):
            continue
        qq = decode_q(e[3:15])
        outs.append({
            "slot": i, "seq": e[0], "in_hits_at_out": e[1], "qptr": f"0x{e[2]:08x}",
            "arm": e[15], "cap_state_at_out": e[16],
            "score": qq["score"], "score_q16": qq["score_q16"],
            "points_px": qq["points_px"], "angles_deg": qq["angles_deg"],
            "tag": qq["tag"], "tag_hex": f"0x{qq['tag'] & 0xffffffff:08x}",
            "q_raw": qq["raw_u32"],
        })

    result = {
        "status": "OK" if info["state"] == 2 and info["same_job_tag_match"] else "INCOMPLETE_OR_TAG_MISMATCH",
        "cap_info": info,
        "param": param,
        "q": q,
        "ring_in": ins,
        "ring_out": outs,
        "meta_bytes": args.meta.stat().st_size,
        "frame_bytes_file": args.frame.stat().st_size,
    }

    if args.frame.exists() and info["frame_len"] > 0:
        raw = args.frame.read_bytes()[:info["frame_len"]]
        b0 = param["b0"]
        Y = extract_y(raw, b0["stride"], b0["w"], b0["h"])
        outdir = args.out_json.parent
        outdir.mkdir(parents=True, exist_ok=True)
        np.save(outdir / "b0_Y.npy", Y)
        Image.fromarray(Y).resize((Y.shape[1] * 3, Y.shape[0] * 3), Image.NEAREST).save(outdir / "b0_Y.png")
        (outdir / "b0_frame_used.bin").write_bytes(raw)
        result["frame"] = {"w": b0["w"], "h": b0["h"], "stride": b0["stride"],
                           "bytes": len(raw), "Y_shape": list(Y.shape),
                           "Y_min": int(Y.min()), "Y_max": int(Y.max()), "Y_mean": float(Y.mean())}
        if info["state"] == 2:
            roi = roi_y_crop(Y, param["roi"])
            np.save(outdir / "roi_Y.npy", roi)
            Image.fromarray(roi).resize((roi.shape[1] * 4, roi.shape[0] * 4), Image.NEAREST).save(outdir / "roi_Y.png")
            result["roi_y_shape"] = list(roi.shape)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": result["status"], "cap_info": info, "param": param, "q": q,
        "n_ring_in": len(ins), "n_ring_out": len(outs),
        "last_out": outs[-1] if outs else None,
        "out": str(args.out_json),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
