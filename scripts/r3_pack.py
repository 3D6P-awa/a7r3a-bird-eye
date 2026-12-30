#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R2 strict packer/verifier for the A7R3 sa_aed.bin N0-N6 op records.

Only PC/offline file processing: this module reads the read-only original
template/records/factory weights and writes nothing unless the selftest or
the CLI caller explicitly asks for an output path.  It never touches the
camera, Flash, or the R1 workspace.

Stable API (import from the main training/export flow):

    import r2_pack
    idx   = r2_pack.get_record_index()          # (ni, oi) -> RecordInfo
    raw   = r2_pack.load_records()              # (ni, oi) -> records_v12 record
    ops   = r2_pack.extract_raw_ops(blob)       # raw storage arrays (padded shape)
    base  = r2_pack.baseline_roundtrip_check()  # 95/95 factory files + repack==template
    export_arrays = model.export_int16_stage74_arrays()   # {ni: [flat int16, ...]}
    pack_input    = r2_pack.select_ops(export_arrays, writable_keys)
    blob  = r2_pack.pack_ops(pack_input, writable_keys, template_path=r2_pack.TEMPLATE_PATH)
    rep   = blob.report                         # bytes subclass carrying .report
    rep   = r2_pack.verify_candidate(candidate_or_bytes, writable_keys,
                                     expected_ops=export_arrays)

Array conventions
-----------------
* ``extract_raw_ops`` returns one int16 ndarray per op with the natural raw
  storage shape derived from the record extents (reverse of the positive
  extents).  Examples: conv weight ``[kw_pad, kh, cin, cout]`` -> raw shape
  ``(cout, cin, kh, kw_pad)``; 2-D matrix ``[d0, d1, 0, 0]`` -> ``(d1, d0)``;
  1-D bias ``[d0, 0, 0, 0]`` -> ``(d0,)``.  Padding lanes are retained.
* ``pack_ops`` / ``verify_candidate(expected_ops=...)`` accept either that
  natural padded raw shape OR the flat C-order ``(span // 2,)`` array returned
  by R1's ``Stage74Torch.export_int16_stage74_arrays()``.  Canonical stripped
  shapes (e.g. the 1350-column FC or 5-wide conv) are deliberately rejected.
* ``pack_ops`` accepts ops keyed by ``(ni, oi)``, a ``list[list[array]]``, or
  the grouped mapping actually returned by R1/R2
  ``export_int16_stage74_arrays()`` (``{ni: [array, ...]}``).  It rejects ANY
  supplied key that is not in ``writable_keys``, even if its array is
  byte-identical to the template.  Therefore when the main flow has a full
  8-group export object, filter it for packing, e.g.
  ``{k: export_arrays[k[0]][k[1]] for k in writable_keys}``.  For
  ``verify_candidate(expected_ops=...)`` a full 95-op dict/list/grouped
  mapping is accepted (N7 stays frozen); only the expected entries are
  compared.
* Padding lanes (static table derived from the Stage74 graph and verified
  against the original bytes) must stay equal to the template padding, which
  is all zero for every padded record.  Nonzero padding is rejected with
  ``PaddingError``; the packer never silently strips or rewrites a padded
  lane.  Callers must keep the real lanes only (or zero padded lanes before
  export).
* N7 is not writable by default: any N7 key in ``writable_keys`` raises
  ``Nested7NotWritableError`` unless ``allow_nested7=True`` is passed.

CLI
---
    python scripts\\r2_pack.py --selftest
    python scripts\\r2_pack.py --verify --candidate CANDIDATE.bin \\
        --writable-from n4n5_n6
    python scripts\\r2_pack.py --verify --candidate CANDIDATE.bin \\
        --writable-from writable_keys.json

``--writable-from`` accepts: a JSON file (list of [ni,oi] pairs, list of
nested indices, or a dict with ``writable_keys`` / ``trainable_keys`` /
``writable_nested_indices`` / ``trainable_mode`` ...), a mode name matching
``r2_stage74.MODE_KEYS`` (n6_18, n4n5_n6, n0n5_n6, all_n0n6), or an inline
spec (``4,5,6``, ``N4,N5,N6``, ``N0-N6``, ``6:7,6:8``, ``(6,7),(6,8)``).
``all_n0n6`` mirrors r2_stage74 exactly (72 ops, excluding angle ops 6/31..36
and dropped ops 6/24,6/25).  Use ``--allow-nested7`` to permit N7 writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants (read-only inputs; paths are fixed by the R2 project contract)
# ---------------------------------------------------------------------------
ROOT = Path(r"E:\Agent")
R3_WORKSPACE = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
RECORDS_PATH = (
    ROOT / "a7r3a-research" / "af-next" / "native-aed-20261225" / "specs" / "records_v12.json"
)
TEMPLATE_PATH = ROOT / "a7r3a-research" / "n15_extracted" / "sabin" / "sa_aed.bin"
WEIGHTS_DIR = ROOT / "另一位R3开发者A协助" / "文件2" / "sa_aed_weights"
REPORT_JSON_PATH = R3_WORKSPACE / "reports" / "r3_pack_selftest.json"
REPORT_TXT_PATH = R3_WORKSPACE / "reports" / "r3_pack_selftest.txt"

EXPECTED_BLOB_SIZE = 1_080_708
EXPECTED_TEMPLATE_SHA256 = "a3e0d18dea450b1faf49ace7cba0ba1eb1cd3f118b88d21e076438b584a2e93d"
EXPECTED_TEMPLATE_MD5 = "4c22de8c53b0a77f63e843bd7675f401"
EXPECTED_GROUP_COUNTS: tuple[int, ...] = (6, 4, 4, 8, 4, 16, 38, 15)
TOTAL_OPS = sum(EXPECTED_GROUP_COUNTS)  # 95

# ---------------------------------------------------------------------------
# Static real-lane sizes for padded storage records.
# Everything not listed here has no padding (real shape == raw shape), except
# conv kernels whose raw kw_pad of 4/8 means real kw 3/5 (deterministic from
# the storage dimension itself).
# ---------------------------------------------------------------------------
CIN_REAL: dict[tuple[int, int], int] = {
    # 1x1 conv weights with padded input-channel lanes: [1,1,cin,cout]
    (3, 3): 30,   # N3 op3: cin 32 -> 30
    (5, 0): 42,   # N5 op0: cin 48 -> 42
    (5, 7): 42,   # N5 op7: cin 48 -> 42
    (5, 14): 42,  # N5 op14: cin 48 -> 42
    (6, 0): 60,   # N6 op0: cin 64 -> 60
    (6, 1): 60,   # N6 op1: cin 64 -> 60
    (6, 3): 60,   # N6 op3: cin 64 -> 60
    (6, 5): 60,   # N6 op5: cin 64 -> 60
    (6, 27): 60,  # N6 op27: cin 64 -> 60
}

COLS_REAL: dict[tuple[int, int], int] = {
    # 2-D FC/SE weights stored as [d1, d0]: real trailing columns
    (3, 1): 30,    # SE FC1 [10,32] -> [10,30]
    (3, 2): 10,    # SE FC2 [30,12] -> [30,10]
    (4, 2): 30,    # SE FC1 [10,32] -> [10,30]
    (4, 3): 10,    # SE FC2 [30,12] -> [30,10]
    (5, 5): 42,    # SE FC1 [14,44] -> [14,42]
    (5, 6): 14,    # SE FC2 [42,16] -> [42,14]
    (5, 11): 42,   # SE FC1 [14,44] -> [14,42]
    (5, 12): 14,   # SE FC2 [42,16] -> [42,14]
    (6, 18): 150,  # SE FC1 [15,152] -> [15,150]
    (6, 19): 15,   # SE FC2 [150,16] -> [150,15]
    (6, 20): 1350, # N6 conv3/FC [100,1352] -> [100,1350]
}

BIAS_REAL: dict[tuple[int, int], int] = {
    # 1-D bias vectors stored padded to a wider width
    (0, 3): 6,     # N0 op3: 8 -> 6
    (1, 1): 6,     # N1 op1: 8 -> 6
    (3, 7): 30,    # N3 op7: 32 -> 30
    (4, 1): 30,    # N4 op1: 32 -> 30
    (5, 2): 42,    # N5 op2: 44 -> 42
    (5, 4): 18,    # N5 op4: 20 -> 18
    (5, 8): 42,    # N5 op8: 44 -> 42
    (5, 10): 42,   # N5 op10: 44 -> 42
    (5, 13): 42,   # N5 op13: 44 -> 42
    (5, 15): 18,   # N5 op15: 20 -> 18
    (6, 8): 30,    # N6 op8: 32 -> 30
    (6, 10): 30,   # N6 op10: 32 -> 30
    (6, 12): 30,   # N6 op12: 32 -> 30
    (6, 14): 30,   # N6 op14: 32 -> 30
    (6, 17): 30,   # N6 op17: 32 -> 30
    (6, 25): 2,    # N6 op25: 4 -> 2
    (6, 28): 2,    # N6 op28: 4 -> 2
    (6, 30): 1,    # N6 op30: 4 -> 1
    (6, 32): 1,    # N6 op32: 4 -> 1
    (6, 34): 1,    # N6 op34: 4 -> 1
    (6, 36): 1,    # N6 op36: 4 -> 1
    (7, 3): 6,     # N7 op3: 8 -> 6
    (7, 9): 1,     # N7 op9: 4 -> 1
    (7, 11): 2,    # N7 op11: 4 -> 2
    (7, 13): 6,    # N7 op13: 8 -> 6
}

# Mode shortcuts mirroring r2_stage74.MODE_KEYS (kept torch-free here).
N6_TRAINABLE_18: set[tuple[int, int]] = {
    (6, 7), (6, 8), (6, 9), (6, 10), (6, 11), (6, 12), (6, 13), (6, 14), (6, 15), (6, 17),
    (6, 20), (6, 21), (6, 22), (6, 23), (6, 26), (6, 28), (6, 29), (6, 30),
}
N4_OPS: set[tuple[int, int]] = {(4, oi) for oi in range(4)}
N5_OPS: set[tuple[int, int]] = {(5, oi) for oi in range(16)}
N0_N3_OPS: set[tuple[int, int]] = (
    {(0, oi) for oi in range(6)}
    | {(1, oi) for oi in range(4)}
    | {(2, oi) for oi in range(4)}
    | {(3, oi) for oi in range(8)}
)
N0_N5_OPS: set[tuple[int, int]] = N0_N3_OPS | N4_OPS | N5_OPS
N0_N6_ALL_OPS: set[tuple[int, int]] = {
    (ni, oi) for ni, cnt in enumerate(EXPECTED_GROUP_COUNTS[:7]) for oi in range(cnt)
}  # all 80 ops in N0..N6
ANGLE_OPS: set[tuple[int, int]] = {(6, 31), (6, 32), (6, 33), (6, 34), (6, 35), (6, 36)}
DROPPED_OPS: set[tuple[int, int]] = {(6, 24), (6, 25)}
N6_SE_AND_PRE_OPS: set[tuple[int, int]] = (
    {(6, oi) for oi in range(38)} - N6_TRAINABLE_18 - ANGLE_OPS - DROPPED_OPS
)
MODE_KEYS: dict[str, set[tuple[int, int]]] = {
    "n6_18": set(N6_TRAINABLE_18),
    "n4n5_n6": set(N4_OPS) | set(N5_OPS) | set(N6_TRAINABLE_18),
    "n0n5_n6": set(N0_N5_OPS) | set(N6_TRAINABLE_18),
    "all_n0n6": set(N0_N5_OPS) | set(N6_TRAINABLE_18) | set(N6_SE_AND_PRE_OPS),
}

__all__ = [
    "ROOT", "R3_WORKSPACE", "RECORDS_PATH", "TEMPLATE_PATH", "WEIGHTS_DIR",
    "REPORT_JSON_PATH", "REPORT_TXT_PATH", "EXPECTED_BLOB_SIZE",
    "EXPECTED_TEMPLATE_SHA256", "EXPECTED_TEMPLATE_MD5", "EXPECTED_GROUP_COUNTS",
    "TOTAL_OPS", "N6_TRAINABLE_18", "N4_OPS", "N5_OPS", "N0_N3_OPS", "N0_N5_OPS",
    "N0_N6_ALL_OPS", "ANGLE_OPS", "DROPPED_OPS", "N6_SE_AND_PRE_OPS", "MODE_KEYS",
    "R2PackError", "TemplateIntegrityError", "RecordsSpecError", "WritableKeysError",
    "InvalidKeyError", "Nested7NotWritableError", "NonWritableKeyError",
    "OpArrayError", "OpDTypeError", "PaddingError", "BlobSizeError",
    "PackInvariantError", "RecordInfo", "PackedBytes", "md5_hex", "sha256_hex",
    "load_records", "get_record_index", "extract_raw_ops",
    "normalize_writable_keys", "select_ops", "pack_ops", "pack_ops_with_report",
    "verify_candidate", "baseline_roundtrip_check", "parse_writable_spec",
    "run_selftest", "build_arg_parser", "main",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class R2PackError(ValueError):
    """Base class for all packer validation errors (is also a ValueError)."""


class TemplateIntegrityError(R2PackError):
    """Template sa_aed.bin does not match the known original bytes/layout."""


class RecordsSpecError(R2PackError):
    """records_v12.json is malformed/inconsistent with the expected 95 ops."""


class WritableKeysError(R2PackError):
    """writable_keys container/key is malformed."""


class InvalidKeyError(WritableKeysError):
    """Unknown op key or malformed key pair."""


class Nested7NotWritableError(WritableKeysError):
    """N7 key supplied without allow_nested7=True."""


class NonWritableKeyError(WritableKeysError):
    """ops supplied a key that is not in writable_keys."""


class OpArrayError(R2PackError):
    """Op array has a wrong type/shape/size for its record span."""


class OpDTypeError(OpArrayError, TypeError):
    """Op array dtype is not int16."""


class PaddingError(OpArrayError):
    """Op array changed a padding lane outside the real tensor."""


class BlobSizeError(R2PackError):
    """Candidate/template blob does not have the fixed 1,080,708-byte size."""


class PackInvariantError(R2PackError, RuntimeError):
    """An internal post-write invariant failed; no candidate should be used."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class RecordInfo:
    ni: int
    oi: int
    data_offset: int
    span: int
    extents: tuple[int, int, int, int]
    strides: tuple[int, int, int, int]
    elem_size: int
    data_sha256: str
    raw_shape: tuple[int, ...]       # natural padded storage shape
    real_shape: tuple[int, ...]      # canonical (non-padding) shape
    padding_mask: np.ndarray         # flat bool mask over raw_shape C-order
    padding_lanes: int

    @property
    def key(self) -> tuple[int, int]:
        return (self.ni, self.oi)

    @property
    def n_elements(self) -> int:
        return self.span // self.elem_size

    @property
    def end(self) -> int:
        return self.data_offset + self.span


class PackedBytes(bytes):
    """``bytes`` subclass returned by pack_ops; carries the pack report."""

    report: dict

    def __new__(cls, data: bytes, report: dict | None = None) -> "PackedBytes":
        obj = super().__new__(cls, data)
        obj.report = report or {}
        return obj


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def md5_hex(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _key_str(key: tuple[int, int]) -> str:
    return f"N{key[0]} op{key[1]}"


def _fmt_keys(keys: Iterable[tuple[int, int]], limit: int = 10) -> str:
    ordered = [_key_str(k) for k in sorted(set(keys))]
    if len(ordered) > limit:
        return "[" + ", ".join(ordered[:limit]) + f", ... +{len(ordered) - limit} more]"
    return "[" + ", ".join(ordered) + "]"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _as_bytes_blob(blob: Any, name: str = "blob") -> bytes:
    if isinstance(blob, bytes):
        return blob
    if isinstance(blob, bytearray):
        return bytes(blob)
    if isinstance(blob, memoryview):
        return blob.tobytes()
    raise TypeError(f"{name} must be bytes/bytearray/memoryview, got {type(blob).__name__}")


# ---------------------------------------------------------------------------
# Records loading / index construction
# ---------------------------------------------------------------------------
_RAW_RECORDS_CACHE: dict[str, dict[tuple[int, int], dict]] = {}
_RECORD_INDEX_CACHE: dict[str, dict[tuple[int, int], RecordInfo]] = {}


def _load_records_raw(records_path: Path | str = RECORDS_PATH) -> dict[tuple[int, int], dict]:
    path = Path(records_path)
    ck = str(path)
    if ck in _RAW_RECORDS_CACHE:
        return _RAW_RECORDS_CACHE[ck]
    if not path.is_file():
        raise RecordsSpecError(f"records spec not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RecordsSpecError(f"cannot parse records spec {path}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("objects_r3a"), list):
        raise RecordsSpecError(f"records spec {path} missing list objects_r3a")
    summary = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    objects = doc["objects_r3a"]
    out: dict[tuple[int, int], dict] = {}
    for pos, obj in enumerate(objects):
        if not isinstance(obj, dict):
            raise RecordsSpecError(f"objects_r3a[{pos}] is not an object")
        for field in ("group", "index", "data_offset", "span", "extents", "strides", "elem_size", "data_sha256"):
            if field not in obj:
                raise RecordsSpecError(f"objects_r3a[{pos}] missing field {field!r}")
        ni = int(obj["group"])
        oi = int(obj["index"])
        key = (ni, oi)
        if key in out:
            raise RecordsSpecError(f"duplicate record key {key}")
        out[key] = obj
    expected_keys = {
        (ni, oi) for ni, cnt in enumerate(EXPECTED_GROUP_COUNTS) for oi in range(cnt)
    }
    if set(out) != expected_keys:
        missing = sorted(expected_keys - set(out))
        extra = sorted(set(out) - expected_keys)
        raise RecordsSpecError(
            f"records_v12 objects_r3a keys mismatch expected 95 ops: "
            f"missing={_fmt_keys(missing)} extra={_fmt_keys(extra)}"
        )
    if summary:
        gc = summary.get("group_counts_r3a")
        if gc is not None and [int(x) for x in gc] != list(EXPECTED_GROUP_COUNTS):
            raise RecordsSpecError(f"summary.group_counts_r3a={gc} != {list(EXPECTED_GROUP_COUNTS)}")
        if "total_object_bytes" in summary:
            total = sum(int(out[k]["span"]) for k in out)
            if int(summary["total_object_bytes"]) != total:
                raise RecordsSpecError(
                    f"summary.total_object_bytes={summary['total_object_bytes']} != sum(span)={total}"
                )
        if summary.get("r3a_sha256") and str(summary["r3a_sha256"]).lower() != EXPECTED_TEMPLATE_SHA256:
            raise RecordsSpecError(
                f"summary.r3a_sha256={summary['r3a_sha256']} != expected {EXPECTED_TEMPLATE_SHA256}"
            )
    _RAW_RECORDS_CACHE[ck] = out
    return out


def load_records(records_path: Path | str = RECORDS_PATH) -> dict[tuple[int, int], dict]:
    """Return a copy of the ``objects_r3a`` mapping ``(ni, oi) -> record``."""
    raw = _load_records_raw(records_path)
    return {
        k: {**v, "extents": list(v["extents"]), "strides": list(v["strides"])}
        for k, v in raw.items()
    }


def _build_record_index(records_path: Path | str = RECORDS_PATH) -> dict[tuple[int, int], RecordInfo]:
    path = Path(records_path)
    ck = str(path)
    if ck in _RECORD_INDEX_CACHE:
        return _RECORD_INDEX_CACHE[ck]
    raw = _load_records_raw(path)
    infos: dict[tuple[int, int], RecordInfo] = {}
    for key in sorted(raw):
        obj = raw[key]
        ni, oi = key
        extents = tuple(int(x) for x in obj["extents"])
        strides = tuple(int(x) for x in obj["strides"])
        if len(extents) != 4 or len(strides) != 4:
            raise RecordsSpecError(f"{_key_str(key)}: extents/strides must have 4 entries")
        if any(x < 0 for x in extents) or any(x < 0 for x in strides):
            raise RecordsSpecError(f"{_key_str(key)}: negative extents/strides")
        active = [x for x in extents if x > 0]
        if not active or any(x == 0 for x in extents[: len(active)]):
            raise RecordsSpecError(f"{_key_str(key)}: unsupported extents ordering {extents}")
        elem_size = int(obj["elem_size"])
        if elem_size != 2:
            raise RecordsSpecError(f"{_key_str(key)}: elem_size={elem_size}, expected 2")
        span = int(obj["span"])
        data_offset = int(obj["data_offset"])
        n_elems = math.prod(active)
        if n_elems * elem_size != span:
            raise RecordsSpecError(
                f"{_key_str(key)}: product(positive extents)*elem_size={n_elems * elem_size} != span={span}"
            )
        raw_shape = tuple(reversed(active))
        if math.prod(raw_shape) != n_elems:
            raise RecordsSpecError(f"{_key_str(key)}: raw_shape product mismatch")
        # Record strides must describe C-order of the natural raw_shape.
        c_strides = [1] * len(raw_shape)
        for i in range(len(raw_shape) - 2, -1, -1):
            c_strides[i] = c_strides[i + 1] * raw_shape[i + 1]
        got = list(reversed(strides[: len(active)]))
        if got != c_strides:
            raise RecordsSpecError(
                f"{_key_str(key)}: strides {strides} do not match C-order of raw_shape {raw_shape} "
                f"(expected reversed subset {list(reversed(c_strides))})"
            )
        if any(s != 0 for s in strides[len(active):]):
            raise RecordsSpecError(f"{_key_str(key)}: trailing strides for zero extents must be 0, got {strides}")

        d0, d1, d2, d3 = extents
        if d1 == 0 and d2 == 0 and d3 == 0:
            real_n = BIAS_REAL.get(key, d0)
            if not (0 < real_n <= d0):
                raise RecordsSpecError(f"{_key_str(key)}: bad real bias size {real_n} for d0={d0}")
            real_shape: tuple[int, ...] = (real_n,)
            mask = np.zeros(raw_shape, dtype=bool)
            mask[real_n:] = True
        elif d2 == 0 and d3 == 0:
            real_cols = COLS_REAL.get(key, d0)
            if not (0 < real_cols <= d0):
                raise RecordsSpecError(f"{_key_str(key)}: bad real column count {real_cols} for d0={d0}")
            real_shape = (d1, real_cols)
            mask = np.zeros((d1, d0), dtype=bool)
            mask[:, real_cols:] = True
        elif d0 > 0 and d1 > 0 and d2 > 0 and d3 > 0:
            kw_pad, kh, cin, cout = extents
            kw_real = 3 if kw_pad == 4 else (5 if kw_pad == 8 else kw_pad)
            cin_real = CIN_REAL.get(key, cin)
            if not (0 < kw_real <= kw_pad and 0 < cin_real <= cin):
                raise RecordsSpecError(
                    f"{_key_str(key)}: bad conv real dims kw_real={kw_real} cin_real={cin_real} for extents={extents}"
                )
            if raw_shape != (cout, cin, kh, kw_pad):
                raise RecordsSpecError(f"{_key_str(key)}: unexpected raw conv shape {raw_shape}")
            real_shape = (cout, cin_real, kh, kw_real)
            mask = np.zeros(raw_shape, dtype=bool)
            mask[:, cin_real:, :, :] = True
            mask[:, :, :, kw_real:] = True
        else:
            raise RecordsSpecError(f"{_key_str(key)}: unsupported extents pattern {extents}")

        # Ensure real_shape fits inside raw_shape and has matching rank.
        if len(real_shape) != len(raw_shape) or any(r > w for r, w in zip(real_shape, raw_shape)):
            raise RecordsSpecError(
                f"{_key_str(key)}: real shape {real_shape} does not fit raw shape {raw_shape}"
            )
        pad_flat = np.ascontiguousarray(mask, dtype=bool).reshape(-1)
        pad_flat.setflags(write=False)
        pad_lanes = int(np.count_nonzero(pad_flat))
        if data_offset < 0 or data_offset + span > EXPECTED_BLOB_SIZE:
            raise RecordsSpecError(
                f"{_key_str(key)}: data range [{data_offset},{data_offset + span}) outside 0..{EXPECTED_BLOB_SIZE}"
            )
        infos[key] = RecordInfo(
            ni=ni,
            oi=oi,
            data_offset=data_offset,
            span=span,
            extents=extents,  # type: ignore[arg-type]
            strides=strides,  # type: ignore[arg-type]
            elem_size=elem_size,
            data_sha256=str(obj["data_sha256"]).lower(),
            raw_shape=raw_shape,
            real_shape=real_shape,
            padding_mask=pad_flat,
            padding_lanes=pad_lanes,
        )

    # Check record data spans are pairwise non-overlapping.
    ordered = sorted(infos.values(), key=lambda r: r.data_offset)
    prev: RecordInfo | None = None
    for rec in ordered:
        if prev is not None and rec.data_offset < prev.end:
            raise RecordsSpecError(
                f"record data spans overlap: {_key_str(prev.key)} [{prev.data_offset},{prev.end}) "
                f"and {_key_str(rec.key)} [{rec.data_offset},{rec.end})"
            )
        prev = rec
    _RECORD_INDEX_CACHE[ck] = infos
    return infos


def get_record_index(records_path: Path | str = RECORDS_PATH) -> dict[tuple[int, int], RecordInfo]:
    """Return a shallow copy of the ``(ni, oi) -> RecordInfo`` mapping."""
    return dict(_build_record_index(records_path))


# ---------------------------------------------------------------------------
# Template validation / extraction
# ---------------------------------------------------------------------------
def _validate_template_blob(
    blob: bytes, records_path: Path | str = RECORDS_PATH, template_path: Path | str | None = None
) -> dict:
    where = f" ({template_path})" if template_path is not None else ""
    if len(blob) != EXPECTED_BLOB_SIZE:
        raise TemplateIntegrityError(
            f"template size {len(blob)} != expected {EXPECTED_BLOB_SIZE}{where}"
        )
    sha = sha256_hex(blob)
    md5 = md5_hex(blob)
    if sha != EXPECTED_TEMPLATE_SHA256:
        raise TemplateIntegrityError(
            f"template sha256 mismatch: got {sha}, expected {EXPECTED_TEMPLATE_SHA256}{where}"
        )
    if md5 != EXPECTED_TEMPLATE_MD5:
        raise TemplateIntegrityError(
            f"template md5 mismatch: got {md5}, expected {EXPECTED_TEMPLATE_MD5}{where}"
        )
    idx = _build_record_index(records_path)
    nonzero_pad_total = 0
    for key in sorted(idx):
        rec = idx[key]
        sl = blob[rec.data_offset: rec.data_offset + rec.span]
        got = sha256_hex(sl)
        if got != rec.data_sha256:
            raise TemplateIntegrityError(
                f"template bytes for {_key_str(key)} sha256 mismatch: got {got}, expected {rec.data_sha256}{where}"
            )
        if rec.padding_lanes:
            flat = np.frombuffer(sl, dtype="<i2").astype(np.int16).reshape(-1)
            nz = int(np.count_nonzero(flat[rec.padding_mask]))
            if nz:
                nonzero_pad_total += nz
                raise TemplateIntegrityError(
                    f"template padding lanes for {_key_str(key)} contain {nz} nonzero value(s); "
                    f"padding map is invalid or template is not the original{where}"
                )
    return {
        "path": str(template_path) if template_path is not None else None,
        "size": len(blob),
        "sha256": sha,
        "md5": md5,
        "sha256_expected": EXPECTED_TEMPLATE_SHA256,
        "md5_expected": EXPECTED_TEMPLATE_MD5,
        "matches_spec": True,
        "record_sha256_matches": len(idx),
        "padding_nonzero_lanes": nonzero_pad_total,
    }


def _load_template(template_path: Path | str = TEMPLATE_PATH, records_path: Path | str = RECORDS_PATH) -> tuple[bytes, dict]:
    p = Path(template_path)
    if not p.is_file():
        raise TemplateIntegrityError(f"template file not found: {p}")
    blob = p.read_bytes()
    info = _validate_template_blob(blob, records_path=records_path, template_path=p)
    return blob, info


def extract_raw_ops(blob: bytes, *, records_path: Path | str = RECORDS_PATH) -> dict[tuple[int, int], np.ndarray]:
    """Extract all 95 op arrays from ``blob`` at their record spans.

    Returned arrays are int16 with the raw padded natural storage shape
    derived from the record extents.  No hash/contents check is done here so
    this can be used on candidate blobs; only the fixed blob size and record
    layout are enforced.
    """
    data = _as_bytes_blob(blob, "blob")
    if len(data) != EXPECTED_BLOB_SIZE:
        raise BlobSizeError(f"blob size {len(data)} != expected {EXPECTED_BLOB_SIZE}")
    idx = _build_record_index(records_path)
    out: dict[tuple[int, int], np.ndarray] = {}
    for key in sorted(idx):
        rec = idx[key]
        sl = data[rec.data_offset: rec.data_offset + rec.span]
        arr = np.frombuffer(sl, dtype="<i2").astype(np.int16).reshape(rec.raw_shape)
        out[key] = arr
    return out


# ---------------------------------------------------------------------------
# Key/ops normalization and input validation
# ---------------------------------------------------------------------------
def _coerce_pair(raw: Any, where: str = "key") -> tuple[int, int]:
    if isinstance(raw, (str, bytes)):
        raise InvalidKeyError(f"{where}: expected (ni, oi) integer pair, got string {raw!r}")
    try:
        pair = tuple(raw)
    except TypeError as exc:
        raise InvalidKeyError(f"{where}: expected (ni, oi) integer pair, got {raw!r}") from exc
    if len(pair) != 2:
        raise InvalidKeyError(f"{where}: expected (ni, oi) pair of length 2, got {raw!r}")
    a, b = pair
    if (
        isinstance(a, (bool, np.bool_))
        or isinstance(b, (bool, np.bool_))
        or not isinstance(a, (int, np.integer))
        or not isinstance(b, (int, np.integer))
    ):
        raise InvalidKeyError(f"{where}: expected integer (ni, oi), got {raw!r}")
    return (int(a), int(b))


def _check_key_exists(key: tuple[int, int], idx: Mapping[tuple[int, int], RecordInfo]) -> None:
    if key not in idx:
        raise InvalidKeyError(
            f"unknown op key {key} ({_key_str(key)}); valid nested indices 0..7 have op counts "
            f"{list(EXPECTED_GROUP_COUNTS)}"
        )


def normalize_writable_keys(
    writable_keys: Iterable[tuple[int, int]],
    allow_nested7: bool = False,
    *,
    records_path: Path | str = RECORDS_PATH,
) -> set[tuple[int, int]]:
    """Validate/normalize a writable key collection; N7 requires allow_nested7=True."""
    idx = _build_record_index(records_path)
    if writable_keys is None:
        raise WritableKeysError("writable_keys must be a set/iterable of (ni, oi) pairs, got None")
    if isinstance(writable_keys, (str, bytes)):
        raise WritableKeysError(
            "writable_keys must be a collection of (ni, oi) pairs, not a string; "
            "use explicit keys or parse_writable_spec()"
        )
    if (
        isinstance(writable_keys, tuple)
        and len(writable_keys) == 2
        and all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in writable_keys)
    ):
        raise WritableKeysError(
            f"writable_keys must be a collection of (ni, oi) pairs, not a single pair {writable_keys}; "
            f"did you mean {{{writable_keys}}}?"
        )
    try:
        iterator = iter(writable_keys)
    except TypeError as exc:
        raise WritableKeysError(
            f"writable_keys must be an iterable of (ni, oi) pairs, got {type(writable_keys).__name__}"
        ) from exc
    keys: set[tuple[int, int]] = set()
    for pos, item in enumerate(iterator):
        key = _coerce_pair(item, where=f"writable_keys[{pos}]")
        _check_key_exists(key, idx)
        if key[0] == 7 and not allow_nested7:
            raise Nested7NotWritableError(
                f"{_key_str(key)} is in nested_index 7, which is not writable by default; "
                f"pass allow_nested7=True explicitly to allow N7 writes"
            )
        keys.add(key)
    return keys


def _coerce_ops_items(
    ops: Any, *, records_path: Path | str = RECORDS_PATH
) -> list[tuple[tuple[int, int], Any]]:
    idx = _build_record_index(records_path)
    items: list[tuple[tuple[int, int], Any]] = []

    def append_group(ni: Any, group: Any) -> None:
        if group is None:
            return
        if isinstance(ni, (bool, np.bool_)) or not isinstance(ni, (int, np.integer)):
            raise OpArrayError(f"ops group key must be an integer nested index 0..7, got {ni!r}")
        gi = int(ni)
        if gi not in range(len(EXPECTED_GROUP_COUNTS)):
            raise OpArrayError(f"ops group index {gi} out of range 0..7")
        if not isinstance(group, (list, tuple)):
            raise OpArrayError(
                f"ops[{gi}] must be a list/tuple of arrays or None, got {type(group).__name__}"
            )
        cnt = EXPECTED_GROUP_COUNTS[gi]
        if len(group) > cnt:
            raise OpArrayError(
                f"ops[{gi}] has {len(group)} entries, exceeding N{gi} op count {cnt}"
            )
        for oi, arr in enumerate(group):
            if arr is None:
                continue
            items.append(((gi, oi), arr))

    if isinstance(ops, Mapping):
        int_keyed = len(ops) > 0 and all(
            isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_))
            for k in ops.keys()
        )
        if int_keyed:
            # Grouped mapping form, e.g. {ni: [array, ...]} returned by
            # export_int16_stage74_arrays() (keys are nested indices).
            for ni in sorted(ops.keys()):
                append_group(ni, ops[ni])
            seen: set[tuple[int, int]] = set()
            for key, _ in items:
                if key in seen:
                    raise OpArrayError(f"duplicate op key {_key_str(key)} in ops")
                seen.add(key)
            return items
        for raw_key, arr in ops.items():
            key = _coerce_pair(raw_key, where="ops key")
            _check_key_exists(key, idx)
            items.append((key, arr))
    elif isinstance(ops, (list, tuple)):
        if len(ops) > 8:
            raise OpArrayError(f"ops list has {len(ops)} groups, expected at most 8 (N0..N7)")
        for ni, group in enumerate(ops):
            append_group(ni, group)
    else:
        raise OpArrayError(
            f"ops must be dict[(ni,oi), ndarray], dict[ni, list[ndarray]], "
            f"or list[list[ndarray]], got {type(ops).__name__}"
        )
    seen: set[tuple[int, int]] = set()
    for key, _ in items:
        if key in seen:
            raise OpArrayError(f"duplicate op key {_key_str(key)} in ops")
        seen.add(key)
    return items


def _validate_op_array(
    key: tuple[int, int], arr: Any, *, records_path: Path | str = RECORDS_PATH
) -> np.ndarray:
    """Validate one op array against its record span; return flat int16 view."""
    idx = _build_record_index(records_path)
    rec = idx[key]
    if not isinstance(arr, np.ndarray):
        raise OpArrayError(
            f"{_key_str(key)}: expected numpy.ndarray, got {type(arr).__name__}"
        )
    if arr.dtype != np.dtype(np.int16):
        raise OpDTypeError(
            f"{_key_str(key)}: dtype must be int16 (little-endian native int16), got {arr.dtype}"
        )
    shape = tuple(int(x) for x in arr.shape)
    if shape not in (rec.raw_shape, (rec.n_elements,)):
        raise OpArrayError(
            f"{_key_str(key)}: shape {shape} rejected; expected raw padded shape {rec.raw_shape} "
            f"or flat ({rec.n_elements},) for record span {rec.span} bytes; "
            f"canonical stripped shapes are not accepted"
        )
    if arr.nbytes != rec.span or arr.size != rec.n_elements:
        raise OpArrayError(
            f"{_key_str(key)}: array byte length {arr.nbytes} (elements {arr.size}) does not match "
            f"record span {rec.span} bytes ({rec.n_elements} int16 elements)"
        )
    flat = np.ascontiguousarray(arr, dtype=np.int16).reshape(-1)
    if rec.padding_lanes:
        nz = flat[rec.padding_mask] != 0
        nz_count = int(np.count_nonzero(nz))
        if nz_count:
            pad_flat_indices = np.flatnonzero(rec.padding_mask)
            bad_indices = pad_flat_indices[nz][:8].tolist()
            raise PaddingError(
                f"{_key_str(key)}: {nz_count}/{rec.padding_lanes} padding lane(s) are nonzero; "
                f"padding lanes must remain equal to template padding (all zero). "
                f"First offending flat indices={bad_indices}; modify real lanes only."
            )
    return flat


def _build_writable_mask(
    wkeys: Iterable[tuple[int, int]],
    idx: Mapping[tuple[int, int], RecordInfo],
    size: int,
) -> np.ndarray:
    mask = np.zeros(size, dtype=bool)
    for key in wkeys:
        rec = idx[key]
        mask[rec.data_offset: rec.data_offset + rec.span] = True
    return mask


# ---------------------------------------------------------------------------
# pack_ops
# ---------------------------------------------------------------------------
def pack_ops_with_report(
    ops: Mapping[tuple[int, int], np.ndarray] | Sequence[Sequence[np.ndarray | None] | None],
    writable_keys: Iterable[tuple[int, int]],
    template_path: Path | str = TEMPLATE_PATH,
    *,
    allow_nested7: bool = False,
    records_path: Path | str = RECORDS_PATH,
) -> tuple[bytes, dict]:
    """Pack only writable ops into a copy of the template; return (bytes, report).

    * ``ops`` may be keyed by ``(ni, oi)``, be ``list[list[array]]``, or be the
      grouped ``{ni: [array, ...]}`` mapping returned by R1/R2
      ``export_int16_stage74_arrays()``.  Use ``select_ops()`` to filter a
      full export object down to writable keys before packing.
    * Any key present in ``ops`` but not in ``writable_keys`` raises
      ``NonWritableKeyError`` (even if unchanged).
    * Writable keys omitted from ``ops`` keep their original template bytes.
    * Arrays must be int16, either the natural padded raw shape or flat
      ``(span//2,)``; padding lanes must stay zero.
    * Post-write invariants are checked before returning; any violation raises
      ``PackInvariantError``.
    """
    idx = _build_record_index(records_path)
    wkeys = normalize_writable_keys(writable_keys, allow_nested7=allow_nested7, records_path=records_path)
    template_blob, tmpl_info = _load_template(template_path, records_path=records_path)
    items = _coerce_ops_items(ops, records_path=records_path)

    non_writable = [key for key, _ in items if key not in wkeys]
    if non_writable:
        raise NonWritableKeyError(
            f"ops contains {len(non_writable)} key(s) not in writable_keys: {_fmt_keys(non_writable)}; "
            f"pack_ops rejects any non-writable key even if unchanged. "
            f"Provide only writable keys ({len(wkeys)} allowed: {_fmt_keys(wkeys)})"
        )

    validated: dict[tuple[int, int], np.ndarray] = {}
    for key, arr in items:
        validated[key] = _validate_op_array(key, arr, records_path=records_path)

    tmpl_ops = extract_raw_ops(template_blob, records_path=records_path)
    buf = bytearray(template_blob)
    for key in sorted(validated):
        rec = idx[key]
        flat = validated[key]
        raw = flat.astype("<i2", copy=False).tobytes()
        if len(raw) != rec.span:
            raise PackInvariantError(
                f"{_key_str(key)}: serialized {len(raw)} bytes != record span {rec.span}"
            )
        buf[rec.data_offset: rec.data_offset + rec.span] = raw
    out = bytes(buf)

    # ---------------- post-write strict checks ----------------
    if len(out) != EXPECTED_BLOB_SIZE:
        raise PackInvariantError(f"output size {len(out)} != {EXPECTED_BLOB_SIZE}")
    tmpl_u8 = np.frombuffer(template_blob, dtype=np.uint8)
    out_u8 = np.frombuffer(out, dtype=np.uint8)
    diff = out_u8 != tmpl_u8
    wmask = _build_writable_mask(wkeys, idx, len(template_blob))
    outside = diff & ~wmask
    changed_total = int(np.count_nonzero(diff))
    outside_count = int(np.count_nonzero(outside))
    if outside_count != 0:
        bad_offsets = np.flatnonzero(outside)[:10].tolist()
        raise PackInvariantError(
            f"internal error: {outside_count} changed byte(s) outside writable record spans "
            f"at offsets {bad_offsets}"
        )
    if not np.array_equal(out_u8[~wmask], tmpl_u8[~wmask]):
        raise PackInvariantError("protected bytes are not byte-identical to template")

    per_record: list[dict] = []
    changed_records: list[dict] = []
    for key in sorted(idx):
        rec = idx[key]
        n = int(np.count_nonzero(diff[rec.data_offset: rec.data_offset + rec.span]))
        entry = {"ni": key[0], "oi": key[1], "changed_bytes": n}
        per_record.append(entry)
        if n:
            changed_records.append({"ni": key[0], "oi": key[1], "changed_bytes": n})
    changed_keys = {(e["ni"], e["oi"]) for e in changed_records}
    if not changed_keys <= set(validated):
        raise PackInvariantError(
            f"internal error: changed records outside provided keys: "
            f"{_fmt_keys(changed_keys - set(validated))}"
        )

    readback = extract_raw_ops(out, records_path=records_path)
    readback_mismatches: list[tuple[int, int]] = []
    for key in sorted(validated):
        if not np.array_equal(readback[key].reshape(-1), validated[key]):
            readback_mismatches.append(key)
    if readback_mismatches:
        raise PackInvariantError(
            f"internal error: readback mismatch for {_fmt_keys(readback_mismatches)}"
        )

    padding_violations: list[tuple[int, int]] = []
    for key in sorted(idx):
        rec = idx[key]
        if rec.padding_lanes:
            a = readback[key].reshape(-1)[rec.padding_mask]
            b = tmpl_ops[key].reshape(-1)[rec.padding_mask]
            if not np.array_equal(a, b):
                padding_violations.append(key)
    if padding_violations:
        raise PackInvariantError(
            f"internal error: padding lanes changed after write for {_fmt_keys(padding_violations)}"
        )
    # Recompute protected bytes explicitly (equivalent to outside_count == 0).
    if not np.array_equal(out_u8[~wmask], tmpl_u8[~wmask]):
        raise PackInvariantError("protected bytes changed after write")

    out_md5 = md5_hex(out)
    out_sha = sha256_hex(out)
    pad_total = sum(rec.padding_lanes for rec in idx.values())
    pad_keys = sum(1 for rec in idx.values() if rec.padding_lanes)
    report = {
        "ok": True,
        "size": len(out),
        "md5": out_md5,
        "sha256": out_sha,
        "template_path": tmpl_info["path"],
        "template_size": tmpl_info["size"],
        "template_md5": tmpl_info["md5"],
        "template_sha256": tmpl_info["sha256"],
        "allow_nested7": bool(allow_nested7),
        "writable_keys": [[k[0], k[1]] for k in sorted(wkeys)],
        "writable_key_count": len(wkeys),
        "writable_bytes": int(np.count_nonzero(wmask)),
        "provided_keys": [[k[0], k[1]] for k in sorted(validated)],
        "provided_key_count": len(validated),
        "changed_byte_count": changed_total,
        "changed_bytes_inside_writable_records": changed_total - outside_count,
        "changed_bytes_outside_writable_records": outside_count,
        "changed_record_count": len(changed_records),
        "changed_records": changed_records,
        "per_record_changed_bytes": per_record,
        "records_checked": len(idx),
        "padding_lanes_total": pad_total,
        "padding_keys_checked": pad_keys,
        "padding_violations_after_write": len(padding_violations),
        "padding_policy": (
            "strict: writable op padding lanes must equal template padding "
            "(all zero in the original); nonzero padding is rejected"
        ),
        "readback_mismatch_keys": [],
        "protected_bytes_equal_template": True,
        "out_of_writable_record_changes": 0,
        "checks": {
            "template_ok": True,
            "inputs_validated": True,
            "shape_dtype_span_ok": True,
            "padding_zero_ok": True,
            "out_of_writable_zero": True,
            "readback_matches_inputs": True,
            "protected_bytes_identical": True,
            "output_size_exact": True,
        },
    }
    return out, report


def select_ops(
    ops: Any,
    writable_keys: Iterable[tuple[int, int]],
    *,
    allow_nested7: bool = False,
    records_path: Path | str = RECORDS_PATH,
) -> dict[tuple[int, int], np.ndarray]:
    """Filter any accepted ops container down to ``writable_keys`` for pack_ops.

    Typical main-flow usage::

        wkeys = model.trainable_ops
        export_arrays = model.export_int16_stage74_arrays()  # {ni: [flat, ...]}
        ops = r2_pack.select_ops(export_arrays, wkeys)
        blob = r2_pack.pack_ops(ops, wkeys)
        verify = r2_pack.verify_candidate(candidate, wkeys, expected_ops=export_arrays)
    """
    wkeys = normalize_writable_keys(
        writable_keys, allow_nested7=allow_nested7, records_path=records_path
    )
    items = _coerce_ops_items(ops, records_path=records_path)
    return {key: arr for key, arr in items if key in wkeys}


def pack_ops(
    ops: Mapping[tuple[int, int], np.ndarray] | Sequence[Sequence[np.ndarray | None] | None],
    writable_keys: Iterable[tuple[int, int]],
    template_path: Path | str = TEMPLATE_PATH,
    *,
    allow_nested7: bool = False,
    records_path: Path | str = RECORDS_PATH,
) -> PackedBytes:
    """Pack writable ops into template bytes; return bytes with ``.report``."""
    blob, report = pack_ops_with_report(
        ops,
        writable_keys,
        template_path=template_path,
        allow_nested7=allow_nested7,
        records_path=records_path,
    )
    return PackedBytes(blob, report)


# ---------------------------------------------------------------------------
# verify_candidate
# ---------------------------------------------------------------------------
def verify_candidate(
    candidate_path_or_bytes: Path | str | bytes | bytearray | memoryview,
    writable_keys: Iterable[tuple[int, int]],
    expected_ops: Mapping[tuple[int, int], np.ndarray] | Sequence[Sequence[np.ndarray | None] | None] | None = None,
    template_path: Path | str = TEMPLATE_PATH,
    *,
    allow_nested7: bool = False,
    records_path: Path | str = RECORDS_PATH,
) -> dict:
    """Verify a candidate blob/path against template, writable set and optional expected ops.

    Returns a JSON-serializable report with ``ok``.  Candidate content/size
    problems are reported as ``ok=False`` (not exceptions); invalid
    writable_keys/template/expected arrays raise configuration errors.
    """
    idx = _build_record_index(records_path)
    wkeys = normalize_writable_keys(writable_keys, allow_nested7=allow_nested7, records_path=records_path)
    template_blob, tmpl_info = _load_template(template_path, records_path=records_path)
    wlist = [[k[0], k[1]] for k in sorted(wkeys)]

    cand_path: str | None = None
    if isinstance(candidate_path_or_bytes, (str, Path)):
        p = Path(candidate_path_or_bytes)
        cand_path = str(p)
        if not p.is_file():
            return {
                "ok": False,
                "size": None,
                "expected_size": EXPECTED_BLOB_SIZE,
                "size_ok": False,
                "md5": None,
                "sha256": None,
                "candidate_path": cand_path,
                "template_path": tmpl_info["path"],
                "template_md5": tmpl_info["md5"],
                "template_sha256": tmpl_info["sha256"],
                "allow_nested7": bool(allow_nested7),
                "writable_keys": wlist,
                "writable_key_count": len(wkeys),
                "changed_byte_count": None,
                "changed_bytes_outside_writable_records": None,
                "out_of_writable_changes_zero": False,
                "padding_ok": False,
                "expected_ops": {"provided": expected_ops is not None, "all_equal": False},
                "errors": [f"candidate file not found: {p}"],
            }
        cand = p.read_bytes()
    elif isinstance(candidate_path_or_bytes, (bytes, bytearray, memoryview)):
        cand = _as_bytes_blob(candidate_path_or_bytes, "candidate")
    else:
        raise TypeError(
            f"candidate must be a path or bytes-like, got {type(candidate_path_or_bytes).__name__}"
        )

    cand_md5 = md5_hex(cand)
    cand_sha = sha256_hex(cand)
    base = {
        "size": len(cand),
        "expected_size": EXPECTED_BLOB_SIZE,
        "md5": cand_md5,
        "sha256": cand_sha,
        "candidate_path": cand_path,
        "template_path": tmpl_info["path"],
        "template_md5": tmpl_info["md5"],
        "template_sha256": tmpl_info["sha256"],
        "allow_nested7": bool(allow_nested7),
        "writable_keys": wlist,
        "writable_key_count": len(wkeys),
    }
    if len(cand) != EXPECTED_BLOB_SIZE:
        return {
            **base,
            "ok": False,
            "size_ok": False,
            "changed_byte_count": None,
            "changed_bytes_outside_writable_records": None,
            "out_of_writable_changes_zero": False,
            "padding_ok": False,
            "expected_ops": {"provided": expected_ops is not None, "all_equal": False},
            "errors": [f"candidate size {len(cand)} != expected {EXPECTED_BLOB_SIZE}"],
        }

    wmask = _build_writable_mask(wkeys, idx, len(template_blob))
    tmpl_u8 = np.frombuffer(template_blob, dtype=np.uint8)
    cand_u8 = np.frombuffer(cand, dtype=np.uint8)
    diff = cand_u8 != tmpl_u8
    changed_total = int(np.count_nonzero(diff))
    outside_mask = diff & ~wmask
    outside_count = int(np.count_nonzero(outside_mask))
    inside_count = changed_total - outside_count

    per_record: list[dict] = []
    changed_records: list[dict] = []
    for key in sorted(idx):
        rec = idx[key]
        n = int(np.count_nonzero(diff[rec.data_offset: rec.data_offset + rec.span]))
        per_record.append({"ni": key[0], "oi": key[1], "changed_bytes": n})
        if n:
            changed_records.append({"ni": key[0], "oi": key[1], "changed_bytes": n})

    tmpl_ops = extract_raw_ops(template_blob, records_path=records_path)
    cand_ops = extract_raw_ops(cand, records_path=records_path)

    padding_violations: list[dict] = []
    padding_changed_lanes = 0
    for key in sorted(idx):
        rec = idx[key]
        if rec.padding_lanes:
            a = cand_ops[key].reshape(-1)[rec.padding_mask]
            b = tmpl_ops[key].reshape(-1)[rec.padding_mask]
            nz = int(np.count_nonzero(a != b))
            if nz:
                padding_violations.append(
                    {"ni": key[0], "oi": key[1], "changed_padding_lanes": nz}
                )
                padding_changed_lanes += nz

    errors: list[str] = []
    if outside_count:
        bad_offsets = np.flatnonzero(outside_mask)[:10].tolist()
        errors.append(
            f"{outside_count} changed byte(s) outside writable record spans (first offsets {bad_offsets})"
        )
    if padding_changed_lanes:
        errors.append(
            f"{padding_changed_lanes} padding lane(s) changed for "
            f"{_fmt_keys([(v['ni'], v['oi']) for v in padding_violations])}"
        )

    exp_report: dict = {
        "provided": expected_ops is not None,
        "compared_keys": 0,
        "keys": [],
        "mismatch_keys": [],
        "all_equal": None,
    }
    expected_ok = True
    if expected_ops is not None:
        items = _coerce_ops_items(expected_ops, records_path=records_path)
        exp_keys: list[tuple[int, int]] = []
        mismatches: list[tuple[int, int]] = []
        for key, arr in items:
            flat = _validate_op_array(key, arr, records_path=records_path)
            exp_keys.append(key)
            if not np.array_equal(cand_ops[key].reshape(-1), flat):
                mismatches.append(key)
        expected_ok = len(mismatches) == 0
        exp_report = {
            "provided": True,
            "compared_keys": len(items),
            "keys": [[k[0], k[1]] for k in sorted(exp_keys)],
            "mismatch_keys": [[k[0], k[1]] for k in sorted(mismatches)],
            "all_equal": expected_ok,
        }
        if mismatches:
            errors.append(
                f"expected_ops mismatch for {len(mismatches)} key(s): {_fmt_keys(mismatches)}"
            )

    ok = (outside_count == 0) and (padding_changed_lanes == 0) and expected_ok
    return {
        **base,
        "ok": ok,
        "size_ok": True,
        "changed_byte_count": changed_total,
        "changed_bytes_inside_writable_records": inside_count,
        "changed_bytes_outside_writable_records": outside_count,
        "out_of_writable_changes_zero": outside_count == 0,
        "protected_bytes_equal_template": outside_count == 0,
        "changed_record_count": len(changed_records),
        "changed_records": changed_records,
        "per_record_changed_bytes": per_record,
        "records_checked": len(idx),
        "records_extracted": len(cand_ops),
        "layout_ok": True,
        "padding_lanes_total": sum(rec.padding_lanes for rec in idx.values()),
        "padding_changed_lanes": padding_changed_lanes,
        "padding_violations": padding_violations,
        "padding_ok": padding_changed_lanes == 0,
        "expected_ops": exp_report,
        "expected_mismatch_keys": exp_report["mismatch_keys"],
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# baseline_roundtrip_check
# ---------------------------------------------------------------------------
def baseline_roundtrip_check(
    weights_dir: Path | str = WEIGHTS_DIR,
    template_path: Path | str = TEMPLATE_PATH,
    *,
    records_path: Path | str = RECORDS_PATH,
) -> dict:
    """Verify 95/95 factory weight files vs template extraction and full repack."""
    idx = _build_record_index(records_path)
    template_blob, tmpl_info = _load_template(template_path, records_path=records_path)
    extracted = extract_raw_ops(template_blob, records_path=records_path)
    wdir = Path(weights_dir)
    manifest_path = wdir / "manifest.json"
    if not manifest_path.is_file():
        raise R2PackError(f"factory weights manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_ops: dict[tuple[int, int], dict] = {}
    for st in manifest.get("stages", []):
        ni = int(st["nested_index"])
        if ni not in range(len(EXPECTED_GROUP_COUNTS)):
            raise RecordsSpecError(f"manifest has invalid nested_index {ni}")
        ops = st.get("ops", [])
        if len(ops) != EXPECTED_GROUP_COUNTS[ni]:
            raise RecordsSpecError(
                f"manifest N{ni} has {len(ops)} ops, expected {EXPECTED_GROUP_COUNTS[ni]}"
            )
        for oi, op in enumerate(ops):
            key = (ni, oi)
            if key in manifest_ops:
                raise RecordsSpecError(f"manifest duplicate key {_key_str(key)}")
            manifest_ops[key] = op
    missing = set(idx) - set(manifest_ops)
    extra = set(manifest_ops) - set(idx)
    if missing or extra:
        raise RecordsSpecError(
            f"manifest keys mismatch records: missing={_fmt_keys(missing)} extra={_fmt_keys(extra)}"
        )

    manifest_mismatches: list[dict] = []
    factory_mismatches: list[dict] = []
    compared = 0
    for key in sorted(idx):
        rec = idx[key]
        op = manifest_ops[key]
        if int(op.get("op_index", -1)) != key[1]:
            manifest_mismatches.append({"ni": key[0], "oi": key[1], "field": "op_index", "got": op.get("op_index")})
        if int(op.get("expected_bytes", -1)) != rec.span:
            manifest_mismatches.append(
                {"ni": key[0], "oi": key[1], "field": "expected_bytes", "got": op.get("expected_bytes"), "expected": rec.span}
            )
        if [int(x) for x in op.get("dims", [])] != list(rec.extents):
            manifest_mismatches.append(
                {"ni": key[0], "oi": key[1], "field": "dims", "got": op.get("dims"), "expected": list(rec.extents)}
            )
        fpath = wdir / str(op.get("file", ""))
        if not op.get("file") or not fpath.is_file():
            factory_mismatches.append(
                {"ni": key[0], "oi": key[1], "file": str(op.get("file")), "error": "file missing"}
            )
            continue
        file_bytes = fpath.read_bytes()
        expected_bytes = extracted[key].astype("<i2", copy=False).tobytes()
        compared += 1
        if len(file_bytes) != rec.span or file_bytes != expected_bytes:
            factory_mismatches.append(
                {
                    "ni": key[0],
                    "oi": key[1],
                    "file": str(op.get("file")),
                    "file_size": len(file_bytes),
                    "expected_span": rec.span,
                    "file_sha256": sha256_hex(file_bytes),
                    "extract_sha256": sha256_hex(expected_bytes),
                }
            )

    manifest_meta_ok = (
        int(manifest.get("total_ops", -1)) == TOTAL_OPS
        and int(manifest.get("exact_matches", -1)) == TOTAL_OPS
        and int(manifest.get("source_size", -1)) == EXPECTED_BLOB_SIZE
        and str(manifest.get("source_sha256", "")).lower() == EXPECTED_TEMPLATE_SHA256
    )
    all_keys = set(idx)
    packed, prep = pack_ops_with_report(
        extracted,
        all_keys,
        template_path=template_path,
        allow_nested7=True,
        records_path=records_path,
    )
    packed_equal = packed == template_blob
    ok = (
        len(extracted) == TOTAL_OPS
        and compared == TOTAL_OPS
        and len(factory_mismatches) == 0
        and len(manifest_mismatches) == 0
        and manifest_meta_ok
        and packed_equal
        and prep["changed_byte_count"] == 0
        and prep["changed_bytes_outside_writable_records"] == 0
    )
    return {
        "ok": ok,
        "template": tmpl_info,
        "manifest_path": str(manifest_path),
        "manifest_total_ops": manifest.get("total_ops"),
        "manifest_exact_matches": manifest.get("exact_matches"),
        "manifest_meta_ok": manifest_meta_ok,
        "manifest_mismatches": manifest_mismatches,
        "extract_count": len(extracted),
        "factory_files_compared": compared,
        "factory_files_byte_equal": compared - len(factory_mismatches),
        "factory_files_total_expected": TOTAL_OPS,
        "factory_mismatches": factory_mismatches,
        "all_factory_files_byte_equal": compared == TOTAL_OPS and len(factory_mismatches) == 0,
        "repack_all95_equals_template": packed_equal,
        "repack_all95_changed_byte_count": prep["changed_byte_count"],
        "repack_all95_changed_bytes_outside_writable_records": prep["changed_bytes_outside_writable_records"],
        "repack_all95_report": prep,
    }


# ---------------------------------------------------------------------------
# Writable spec parsing (CLI --writable-from)
# ---------------------------------------------------------------------------
def _all_ops_for_groups(groups: Iterable[int]) -> set[tuple[int, int]]:
    idx = _build_record_index()
    keys: set[tuple[int, int]] = set()
    for g in groups:
        gi = int(g)
        if gi not in range(8):
            raise InvalidKeyError(f"nested group index {gi} out of range 0..7")
        keys |= {k for k in idx if k[0] == gi}
    return keys


def _resolve_mode(mode: str) -> set[tuple[int, int]]:
    name = mode.strip().lower()
    if name not in MODE_KEYS:
        raise WritableKeysError(
            f"unknown writable mode {mode!r}; choose from {sorted(MODE_KEYS)} or provide explicit keys"
        )
    return set(MODE_KEYS[name])


def _parse_group_token(tok: str) -> set[tuple[int, int]]:
    t = tok.strip()
    m = re.fullmatch(r"[Nn]?(\d+)\s*[-~]\s*[Nn]?(\d+)", t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            a, b = b, a
        return _all_ops_for_groups(range(a, b + 1))
    m = re.fullmatch(r"[Nn]?(\d+)", t)
    if m:
        return _all_ops_for_groups([int(m.group(1))])
    raise WritableKeysError(f"cannot parse writable token {tok!r}")


def _keys_from_sequence(seq: Any) -> set[tuple[int, int]]:
    if isinstance(seq, (str, bytes)) or not isinstance(seq, (list, tuple)):
        raise WritableKeysError(f"expected list of writable keys/groups, got {type(seq).__name__}")
    keys: set[tuple[int, int]] = set()
    for item in seq:
        if isinstance(item, (bool, np.bool_)):
            raise WritableKeysError(f"invalid writable entry {item!r}")
        if isinstance(item, (int, np.integer)):
            keys |= _all_ops_for_groups([int(item)])
        elif isinstance(item, str):
            t = item.strip()
            m = re.fullmatch(r"[Nn]?(\d+)\s*[:/]\s*(\d+)", t)
            if m:
                keys.add((int(m.group(1)), int(m.group(2))))
            else:
                keys |= _parse_group_token(t)
        elif isinstance(item, (list, tuple)):
            vals = list(item)
            if len(vals) == 2 and all(
                isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in vals
            ):
                # [[ni,oi], ...] is a key; [a,b] nested groups is ambiguous but
                # within a list context a 2-int sub-list is treated as a key.
                keys.add((int(vals[0]), int(vals[1])))
            elif vals and all(
                isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in vals
            ):
                keys |= _all_ops_for_groups([int(x) for x in vals])
            else:
                raise WritableKeysError(f"invalid writable list entry {item!r}")
        elif isinstance(item, dict):
            if "ni" in item and "oi" in item:
                keys.add((int(item["ni"]), int(item["oi"])))
            elif "group" in item and "index" in item:
                keys.add((int(item["group"]), int(item["index"])))
            else:
                raise WritableKeysError(f"invalid writable dict entry {item!r}")
        else:
            raise WritableKeysError(f"invalid writable entry {item!r}")
    return keys


def _keys_from_json_obj(obj: Any) -> set[tuple[int, int]]:
    if isinstance(obj, list):
        return _keys_from_sequence(obj)
    if isinstance(obj, dict):
        for field in (
            "trainable_mode", "writable_mode", "mode",
            "trained_scope", "trainable", "writable_scope",
        ):
            if isinstance(obj.get(field), str):
                return _resolve_mode(obj[field])
        if isinstance(obj.get("args"), dict):
            for field in ("trainable", "trainable_mode", "mode", "trained_scope"):
                if isinstance(obj["args"].get(field), str):
                    return _resolve_mode(obj["args"][field])
        if isinstance(obj.get("trainable_params"), list):
            tp_keys: set[tuple[int, int]] | None = set()
            for entry in obj["trainable_params"]:
                name = entry.get("name") if isinstance(entry, dict) else entry
                if not isinstance(name, str):
                    tp_keys = None
                    break
                m = re.search(r"w_(\d+)_(\d+)(?:$|\.)", name.strip())
                if not m:
                    tp_keys = None
                    break
                tp_keys.add((int(m.group(1)), int(m.group(2))))
            if tp_keys:
                return tp_keys
        for field in ("writable_keys", "trainable_keys", "writable_ops", "trainable_ops", "keys", "ops"):
            if field in obj:
                return _keys_from_sequence(obj[field])
        for field in ("writable_nested_indices", "writable_groups", "nested_indices"):
            if field in obj:
                groups = obj[field]
                if isinstance(groups, (str, bytes)) or not isinstance(groups, (list, tuple)):
                    raise WritableKeysError(f"{field} must be a list of nested indices")
                return _all_ops_for_groups([int(x) for x in groups])
        # Mapping of "ni:oi"/"ni,oi" -> truthy flag.
        parsed: set[tuple[int, int]] = set()
        all_pair_map = True
        for k, v in obj.items():
            if isinstance(k, str):
                m = re.fullmatch(r"[Nn]?(\d+)\s*[:/,]\s*(\d+)", k.strip())
                if m:
                    if v:
                        parsed.add((int(m.group(1)), int(m.group(2))))
                    continue
            all_pair_map = False
            break
        if all_pair_map and parsed:
            return parsed
        raise WritableKeysError(
            "unsupported writable JSON object; expected one of fields "
            "writable_keys/trainable_keys/writable_ops/trainable_ops/keys/ops/"
            "writable_nested_indices/writable_groups/nested_indices/trainable_mode/mode"
        )
    raise WritableKeysError(f"unsupported writable JSON root type {type(obj).__name__}")


def _parse_inline_writable_spec(spec: str) -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = set()
    work = spec
    # Explicit pairs: (6,7), (6:7), 6:7, N6:7
    patterns = [
        r"\(\s*[Nn]?(\d+)\s*[,:]\s*(\d+)\s*\)",
        r"[Nn]?(\d+)\s*[:/]\s*(\d+)",
    ]
    for pat in patterns:
        for m in re.finditer(pat, work):
            keys.add((int(m.group(1)), int(m.group(2))))
        work = re.sub(pat, " ", work)
    work = work.replace("+", " ").replace("(", " ").replace(")", " ")
    tokens = [t for t in re.split(r"[,;\s]+", work) if t]
    for tok in tokens:
        keys |= _parse_group_token(tok)
    return keys


def parse_writable_spec(spec: Any) -> set[tuple[int, int]]:
    """Parse CLI/JSON/inline writable-key specification into raw key set."""
    if isinstance(spec, (list, tuple, dict)):
        return _keys_from_json_obj(spec)
    if not isinstance(spec, str):
        raise WritableKeysError(f"writable spec must be a string/path/list/dict, got {type(spec).__name__}")
    s = spec.strip()
    if not s:
        return set()
    if s.lower() in MODE_KEYS:
        return _resolve_mode(s)
    p = Path(s)
    if p.is_file():
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise WritableKeysError(f"cannot parse writable JSON {p}: {exc}") from exc
        return _keys_from_json_obj(obj)
    return _parse_inline_writable_spec(s)


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
_REP_KEYS: list[tuple[int, int]] = [
    # N0-N2: padded-kw conv weights + padded/exact biases
    (0, 0), (0, 3),
    (1, 2), (1, 1),
    (2, 2), (2, 1),
    # N3: SE FC padded cols/rows, 1x1 conv padded cin, conv padded kw, padded bias
    (3, 1), (3, 2), (3, 3), (3, 6), (3, 7),
    # N4: conv padded kw, SE FC1/FC2 padded cols, padded bias
    (4, 0), (4, 1), (4, 2), (4, 3),
    # N5: 1x1 conv padded cin, conv padded kw, padded biases, SE FC1/FC2 padded cols
    (5, 0), (5, 1), (5, 2), (5, 5), (5, 6), (5, 14), (5, 15),
    # N6: 1x1 conv padded cin, conv5 padded kw, padded bias, SE FC1/FC2 padded cols,
    #     conv3/FC1350 padded cols, FC heads (weights + exact/padded biases), exact bias
    (6, 0), (6, 7), (6, 8), (6, 18), (6, 19), (6, 20), (6, 21),
    (6, 22), (6, 23), (6, 25), (6, 30), (6, 37),
]

_PACK_SUMMARY_KEYS = (
    "ok", "size", "md5", "sha256", "template_sha256", "template_md5",
    "writable_key_count", "writable_bytes", "provided_key_count",
    "changed_byte_count", "changed_bytes_inside_writable_records",
    "changed_bytes_outside_writable_records", "changed_record_count",
    "records_checked", "padding_lanes_total", "padding_violations_after_write",
    "out_of_writable_record_changes", "protected_bytes_equal_template",
    "readback_mismatch_keys",
)

_VERIFY_SUMMARY_KEYS = (
    "ok", "size", "size_ok", "md5", "sha256", "changed_byte_count",
    "changed_bytes_inside_writable_records", "changed_bytes_outside_writable_records",
    "out_of_writable_changes_zero", "protected_bytes_equal_template",
    "changed_record_count", "padding_lanes_total", "padding_changed_lanes",
    "padding_ok", "expected_ops", "expected_mismatch_keys", "errors",
)


def _pack_summary(rep: Mapping[str, Any]) -> dict:
    return {k: rep.get(k) for k in _PACK_SUMMARY_KEYS}


def _verify_summary(rep: Mapping[str, Any]) -> dict:
    return {k: rep.get(k) for k in _VERIFY_SUMMARY_KEYS}


def _make_mod_array(
    key: tuple[int, int],
    template_ops: Mapping[tuple[int, int], np.ndarray],
    *,
    n_mod: int = 3,
) -> np.ndarray:
    """Return a copy of template op with tiny real-lane changes (no padding touched)."""
    rec = _build_record_index()[key]
    flat = template_ops[key].reshape(-1).copy()
    real_idx = (
        np.flatnonzero(~rec.padding_mask)
        if rec.padding_lanes
        else np.arange(flat.size, dtype=np.int64)
    )
    if real_idx.size == 0:
        raise AssertionError(f"{_key_str(key)} has no real lane")
    candidates = [
        int(real_idx[0]),
        int(real_idx[real_idx.size // 2]),
        int(real_idx[-1]),
        int(real_idx[real_idx.size // 4]),
        int(real_idx[(3 * real_idx.size) // 4]),
    ]
    picks: list[int] = []
    for idx in candidates:
        if idx not in picks:
            picks.append(idx)
        if len(picks) >= n_mod:
            break
    deltas = [1, -1, 1, -1, 1]
    for j, idx in enumerate(picks):
        v = int(flat[idx])
        d = deltas[j % len(deltas)]
        if d > 0 and v >= 32767:
            d = -1
        elif d < 0 and v <= -32768:
            d = 1
        if d == 0:
            raise AssertionError("zero delta")
        flat[idx] = np.int16(v + d)
    return flat.reshape(template_ops[key].shape).copy()


def _make_mods(
    keys: Iterable[tuple[int, int]], template_ops: Mapping[tuple[int, int], np.ndarray]
) -> dict[tuple[int, int], np.ndarray]:
    return {k: _make_mod_array(k, template_ops) for k in keys}


def _spans_equal(blob_a: bytes, blob_b: bytes, keys: Iterable[tuple[int, int]]) -> bool:
    idx = _build_record_index()
    for key in keys:
        rec = idx[key]
        if blob_a[rec.data_offset: rec.data_offset + rec.span] != blob_b[rec.data_offset: rec.data_offset + rec.span]:
            return False
    return True


def _record_changed_keys(blob_a: bytes, blob_b: bytes) -> list[tuple[int, int]]:
    idx = _build_record_index()
    out: list[tuple[int, int]] = []
    for key in sorted(idx):
        rec = idx[key]
        if blob_a[rec.data_offset: rec.data_offset + rec.span] != blob_b[rec.data_offset: rec.data_offset + rec.span]:
            out.append(key)
    return out


def _build_selftest_txt(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    summary = report.get("summary", {})
    lines.append(f"R2 pack selftest: {'OK' if report.get('ok') else 'FAILED'}")
    lines.append(f"generated_at: {report.get('generated_at')}")
    lines.append(f"checks: {summary.get('checks_passed', 0)}/{summary.get('checks_total', 0)} passed, "
                 f"{summary.get('checks_failed', 0)} failed")
    tmpl = report.get("template", {})
    lines.append(
        f"template: size={tmpl.get('size')} sha256={tmpl.get('sha256')} md5={tmpl.get('md5')}"
    )
    base = report.get("baseline", {})
    lines.append(
        "baseline: "
        f"extract={base.get('extract_count')} "
        f"factory_byte_equal={base.get('factory_files_byte_equal')}/{base.get('factory_files_total_expected')} "
        f"repack_all95_equals_template={base.get('repack_all95_equals_template')} "
        f"changed_bytes={base.get('repack_all95_changed_byte_count')} "
        f"outside={base.get('repack_all95_changed_bytes_outside_writable_records')}"
    )
    pad = report.get("padding", {})
    lines.append(
        f"padding: total_lanes={pad.get('total_lanes')} "
        f"keys_with_padding={pad.get('key_count_with_padding')} "
        f"template_nonzero_lanes={pad.get('template_nonzero_lanes')}"
    )
    lines.append("cases:")
    for name, case in report.get("cases", {}).items():
        if case.get("ok"):
            lines.append(
                f"  - {name}: OK writable={case.get('writable_key_count')} "
                f"changed_bytes={case.get('changed_byte_count')} "
                f"outside={case.get('changed_bytes_outside_writable_records')} "
                f"verify_ok={case.get('verify_ok')}"
            )
        else:
            lines.append(f"  - {name}: FAILED error={case.get('error') or case.get('failed_checks')}")
    errs = report.get("error_tests", [])
    errs_ok = sum(1 for e in errs if e.get("passed"))
    lines.append(f"error_tests: {errs_ok}/{len(errs)} raised the expected exception")
    for e in errs:
        if not e.get("passed"):
            lines.append(
                f"  - FAILED {e.get('name')}: expected {e.get('expected_exception')}, "
                f"got {e.get('exception_type')} msg={e.get('message')}"
            )
    tam = report.get("tamper_tests", [])
    tam_ok = sum(1 for t in tam if t.get("passed"))
    lines.append(f"tamper_tests: {tam_ok}/{len(tam)} correctly rejected/reported")
    for t in tam:
        if not t.get("passed"):
            lines.append(f"  - FAILED {t.get('name')}: ok={t.get('actual_ok')} errors={t.get('errors')}")
    failed_checks = [c for c in report.get("checks", []) if not c.get("ok")]
    if failed_checks:
        lines.append("failed checks:")
        for c in failed_checks:
            lines.append(f"  - {c.get('name')}: {c.get('detail')}")
    if report.get("fatal_error"):
        lines.append(f"fatal_error: {report.get('fatal_error')}")
    lines.append(f"json_report: {report.get('report_paths', {}).get('json')}")
    return "\n".join(lines) + "\n"


def run_selftest(
    report_json_path: Path | str = REPORT_JSON_PATH,
    report_txt_path: Path | str = REPORT_TXT_PATH,
) -> dict:
    """Run the full R2 packer selftest and write JSON + TXT reports."""
    t0 = time.time()
    started = datetime.now(timezone.utc).astimezone()
    checks: list[dict] = []
    error_tests: list[dict] = []
    tamper_tests: list[dict] = []
    cases: dict[str, dict] = {}
    report: dict[str, Any] = {
        "ok": False,
        "tool": "r2_pack.py",
        "generated_at": started.isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "executable": sys.executable,
        },
        "paths": {
            "records": str(RECORDS_PATH),
            "template": str(TEMPLATE_PATH),
            "weights_dir": str(WEIGHTS_DIR),
            "report_json": str(report_json_path),
            "report_txt": str(report_txt_path),
        },
        "cases": cases,
        "error_tests": error_tests,
        "tamper_tests": tamper_tests,
    }

    def add_check(name: str, ok: bool, detail: Any = None) -> bool:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    def expect_raises(name: str, fn, expected_type: type[BaseException]) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            passed = isinstance(exc, expected_type)
            entry = {
                "name": name,
                "passed": passed,
                "expected_exception": expected_type.__name__,
                "raised": True,
                "exception_type": type(exc).__name__,
                "message": str(exc)[:600],
            }
        else:
            entry = {
                "name": name,
                "passed": False,
                "expected_exception": expected_type.__name__,
                "raised": False,
                "exception_type": None,
                "message": "no exception raised",
            }
        error_tests.append(entry)
        add_check(f"error_test::{name}", entry["passed"], f"{entry['exception_type']}: {entry['message']}")

    try:
        # ---------------- setup & records metadata ----------------
        idx = _build_record_index()
        raw_records = load_records()
        template_blob, tmpl_info = _load_template(TEMPLATE_PATH)
        template_ops = extract_raw_ops(template_blob)
        report["template"] = tmpl_info

        group_counts = [sum(1 for k in idx if k[0] == g) for g in range(8)]
        spans_sorted = sorted((rec.data_offset, rec.end) for rec in idx.values())
        no_overlap = all(
            spans_sorted[i][1] <= spans_sorted[i + 1][0] for i in range(len(spans_sorted) - 1)
        )
        record_sha_matches = sum(
            1
            for rec in idx.values()
            if sha256_hex(template_blob[rec.data_offset: rec.data_offset + rec.span]) == rec.data_sha256
        )
        report["records"] = {
            "count": len(idx),
            "group_counts": group_counts,
            "expected_group_counts": list(EXPECTED_GROUP_COUNTS),
            "total_span_bytes": sum(rec.span for rec in idx.values()),
            "summary_total_object_bytes": sum(int(v["span"]) for v in raw_records.values()),
            "spans_non_overlapping": no_overlap,
            "record_sha256_matches_template": record_sha_matches,
            "strides_c_order_ok": True,
            "template_sha256_matches_spec": tmpl_info["sha256"] == EXPECTED_TEMPLATE_SHA256,
            "template_md5_matches_spec": tmpl_info["md5"] == EXPECTED_TEMPLATE_MD5,
            "extract_count": len(template_ops),
        }
        add_check("records_count_95", len(idx) == TOTAL_OPS, len(idx))
        add_check("records_group_counts", group_counts == list(EXPECTED_GROUP_COUNTS), group_counts)
        add_check("records_spans_non_overlapping", no_overlap)
        add_check("records_all_sha256_match_template", record_sha_matches == TOTAL_OPS, record_sha_matches)
        add_check("template_sha256_matches_spec", tmpl_info["sha256"] == EXPECTED_TEMPLATE_SHA256)
        add_check("template_md5_matches_spec", tmpl_info["md5"] == EXPECTED_TEMPLATE_MD5)
        add_check("extract_95_arrays", len(template_ops) == TOTAL_OPS and set(template_ops) == set(idx))

        # ---------------- padding metadata ----------------
        pad_per_group = {
            str(g): int(sum(rec.padding_lanes for rec in idx.values() if rec.ni == g)) for g in range(8)
        }
        pad_total = int(sum(rec.padding_lanes for rec in idx.values()))
        pad_key_count = int(sum(1 for rec in idx.values() if rec.padding_lanes))
        tmpl_nonzero = 0
        for key, rec in idx.items():
            if rec.padding_lanes:
                tmpl_nonzero += int(
                    np.count_nonzero(template_ops[key].reshape(-1)[rec.padding_mask])
                )
        report["padding"] = {
            "total_lanes": pad_total,
            "per_group_lanes": pad_per_group,
            "key_count_with_padding": pad_key_count,
            "template_nonzero_lanes": tmpl_nonzero,
            "policy": "padding lanes compared against template; all original padding lanes are zero",
        }
        add_check("padding_total_positive", pad_total > 0, pad_total)
        add_check("padding_keys_positive", pad_key_count > 0, pad_key_count)
        add_check("padding_template_all_zero", tmpl_nonzero == 0, tmpl_nonzero)

        # ---------------- baseline ----------------
        try:
            baseline = baseline_roundtrip_check()
            report["baseline"] = baseline
            add_check("baseline_ok", baseline["ok"])
            add_check(
                "baseline_factory_95_of_95_byte_equal",
                baseline["factory_files_compared"] == TOTAL_OPS
                and baseline["factory_files_byte_equal"] == TOTAL_OPS
                and baseline["all_factory_files_byte_equal"],
                {
                    "compared": baseline["factory_files_compared"],
                    "byte_equal": baseline["factory_files_byte_equal"],
                    "mismatches": baseline["factory_mismatches"],
                },
            )
            add_check(
                "baseline_repack_all95_equals_template",
                baseline["repack_all95_equals_template"]
                and baseline["repack_all95_changed_byte_count"] == 0
                and baseline["repack_all95_changed_bytes_outside_writable_records"] == 0,
                {
                    "equals": baseline["repack_all95_equals_template"],
                    "changed": baseline["repack_all95_changed_byte_count"],
                    "outside": baseline["repack_all95_changed_bytes_outside_writable_records"],
                },
            )
        except Exception as exc:  # noqa: BLE001
            report["baseline"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                  "traceback": traceback.format_exc()}
            add_check("baseline_ok", False, f"{type(exc).__name__}: {exc}")

        # ---------------- (b) representative changes across N0-N6 ----------------
        rep_mods = _make_mods(_REP_KEYS, template_ops)
        rep_blob: bytes | None = None
        rep_verify: dict | None = None
        try:
            packed = pack_ops(rep_mods, N0_N6_ALL_OPS)
            rep_blob = bytes(packed)
            prep = packed.report
            vrep = verify_candidate(rep_blob, N0_N6_ALL_OPS, expected_ops=rep_mods)
            rep_verify = vrep
            changed_keys_expected = sorted(rep_mods)
            changed_keys_actual = sorted((e["ni"], e["oi"]) for e in prep["changed_records"])
            roundtrip_ok = all(
                np.array_equal(extract_raw_ops(rep_blob)[k].reshape(-1), rep_mods[k].reshape(-1))
                for k in rep_mods
            )
            pad_ok_out = all(
                int(np.count_nonzero(
                    extract_raw_ops(rep_blob)[k].reshape(-1)[idx[k].padding_mask]
                )) == 0
                for k in idx if idx[k].padding_lanes
            )
            case = {
                "ok": bool(prep["ok"] and vrep["ok"]),
                "writable_key_count": len(N0_N6_ALL_OPS),
                "changed_record_keys": [[k[0], k[1]] for k in changed_keys_actual],
                "changed_byte_count": prep["changed_byte_count"],
                "changed_bytes_outside_writable_records": prep["changed_bytes_outside_writable_records"],
                "changed_bytes_inside_writable_records": prep["changed_bytes_inside_writable_records"],
                "verify_ok": bool(vrep["ok"]),
                "verify_outside": vrep["changed_bytes_outside_writable_records"],
                "verify_padding_changed_lanes": vrep["padding_changed_lanes"],
                "verify_expected_all_equal": vrep["expected_ops"].get("all_equal"),
                "roundtrip_equal": bool(roundtrip_ok),
                "padding_all_zero_after_pack": bool(pad_ok_out),
                "pack": prep,
                "verify": vrep,
            }
            cases["representative_all_n0n6"] = case
            add_check("rep_all_n0n6_pack_ok", prep["ok"])
            add_check(
                "rep_all_n0n6_changed_keys_match",
                changed_keys_actual == changed_keys_expected,
                {"expected_count": len(changed_keys_expected), "actual_count": len(changed_keys_actual)},
            )
            add_check(
                "rep_all_n0n6_changed_bytes_positive",
                prep["changed_byte_count"] > 0
                and prep["changed_byte_count"]
                == sum(e["changed_bytes"] for e in prep["per_record_changed_bytes"]),
                prep["changed_byte_count"],
            )
            add_check(
                "rep_all_n0n6_out_of_writable_zero",
                prep["changed_bytes_outside_writable_records"] == 0
                and vrep["changed_bytes_outside_writable_records"] == 0,
                {
                    "pack_outside": prep["changed_bytes_outside_writable_records"],
                    "verify_outside": vrep["changed_bytes_outside_writable_records"],
                },
            )
            add_check("rep_all_n0n6_verify_ok", vrep["ok"], vrep["errors"])
            add_check(
                "rep_all_n0n6_expected_equal",
                vrep["expected_ops"].get("all_equal") is True and vrep["expected_mismatch_keys"] == [],
            )
            add_check("rep_all_n0n6_roundtrip_equal", roundtrip_ok)
            add_check(
                "rep_all_n0n6_padding_unchanged",
                vrep["padding_changed_lanes"] == 0 and pad_ok_out,
                {"padding_changed_lanes": vrep["padding_changed_lanes"]},
            )
            add_check(
                "rep_all_n0n6_protected_bytes_equal",
                prep["protected_bytes_equal_template"] and prep["out_of_writable_record_changes"] == 0,
            )
        except Exception as exc:  # noqa: BLE001
            cases["representative_all_n0n6"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("rep_all_n0n6_pack_ok", False, f"{type(exc).__name__}: {exc}")

        # ---- flat arrays + list-of-lists (R1 export compatibility) ----
        try:
            flat_mods = {k: rep_mods[k].reshape(-1) for k in _REP_KEYS}
            packed_flat = pack_ops(flat_mods, set(_REP_KEYS))
            vflat = verify_candidate(bytes(packed_flat), set(_REP_KEYS), expected_ops=flat_mods)
            flat_ok = (
                packed_flat.report["ok"] and vflat["ok"] and rep_blob is not None
                and bytes(packed_flat) == rep_blob
            )
            cases["representative_writable_set_flat"] = {
                "ok": bool(flat_ok),
                "writable_key_count": len(_REP_KEYS),
                "changed_byte_count": packed_flat.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_flat.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(vflat["ok"]),
                "equals_full_writable_natural_shape_case": bool(rep_blob is not None and bytes(packed_flat) == rep_blob),
                "pack": _pack_summary(packed_flat.report),
                "verify": _verify_summary(vflat),
            }
            add_check(
                "flat_arrays_accepted_and_equal_to_natural_shape",
                flat_ok,
                {"verify_ok": vflat["ok"], "outside": packed_flat.report["changed_bytes_outside_writable_records"]},
            )

            list_ops: list[list[np.ndarray | None]] = []
            for ni in range(7):
                group: list[np.ndarray | None] = []
                for oi in range(EXPECTED_GROUP_COUNTS[ni]):
                    k = (ni, oi)
                    group.append(rep_mods[k].reshape(-1) if k in rep_mods else template_ops[k].reshape(-1))
                list_ops.append(group)
            packed_list = pack_ops(list_ops, N0_N6_ALL_OPS)
            vlist = verify_candidate(bytes(packed_list), N0_N6_ALL_OPS, expected_ops=list_ops)
            full_list_ops = list_ops + [
                [template_ops[(7, oi)].reshape(-1) for oi in range(EXPECTED_GROUP_COUNTS[7])]
            ]
            v_full_list = verify_candidate(
                bytes(packed_list), N0_N6_ALL_OPS, expected_ops=full_list_ops
            )
            # Exact R1/R2 export_int16_stage74_arrays() form: {ni: [flat array, ...]}
            grouped_full: dict[int, list[np.ndarray]] = {
                ni: [
                    (
                        rep_mods[(ni, oi)].reshape(-1)
                        if (ni, oi) in rep_mods
                        else template_ops[(ni, oi)].reshape(-1)
                    )
                    for oi in range(EXPECTED_GROUP_COUNTS[ni])
                ]
                for ni in range(8)
            }
            grouped_n0n6 = {ni: grouped_full[ni] for ni in range(7)}
            packed_grouped = pack_ops(grouped_n0n6, N0_N6_ALL_OPS)
            v_grouped = verify_candidate(
                bytes(packed_grouped), N0_N6_ALL_OPS, expected_ops=grouped_full
            )
            list_ok = (
                packed_list.report["ok"] and vlist["ok"] and rep_blob is not None
                and bytes(packed_list) == rep_blob
            )
            cases["representative_list_of_lists_flat"] = {
                "ok": bool(list_ok),
                "writable_key_count": len(N0_N6_ALL_OPS),
                "changed_byte_count": packed_list.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_list.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(vlist["ok"]),
                "equals_full_writable_natural_shape_case": bool(rep_blob is not None and bytes(packed_list) == rep_blob),
                "pack": _pack_summary(packed_list.report),
                "verify": _verify_summary(vlist),
            }
            cases["representative_expected_full_95_list"] = {
                "ok": bool(v_full_list["ok"]),
                "writable_key_count": len(N0_N6_ALL_OPS),
                "expected_compared_keys": v_full_list["expected_ops"].get("compared_keys"),
                "expected_all_equal": v_full_list["expected_ops"].get("all_equal"),
                "errors": v_full_list["errors"],
                "verify": _verify_summary(v_full_list),
            }
            grouped_ok = (
                packed_grouped.report["ok"] and v_grouped["ok"] and rep_blob is not None
                and bytes(packed_grouped) == rep_blob
                and v_grouped["expected_ops"].get("compared_keys") == TOTAL_OPS
            )
            selected_ops = select_ops(grouped_full, N0_N6_ALL_OPS)
            packed_selected = pack_ops(selected_ops, N0_N6_ALL_OPS)
            selected_ok = (
                set(selected_ops) == N0_N6_ALL_OPS
                and packed_selected.report["ok"]
                and rep_blob is not None
                and bytes(packed_selected) == rep_blob
            )
            cases["representative_grouped_mapping_export_format"] = {
                "ok": bool(grouped_ok),
                "writable_key_count": len(N0_N6_ALL_OPS),
                "changed_byte_count": packed_grouped.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_grouped.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(v_grouped["ok"]),
                "expected_compared_keys": v_grouped["expected_ops"].get("compared_keys"),
                "expected_all_equal": v_grouped["expected_ops"].get("all_equal"),
                "equals_full_writable_natural_shape_case": bool(rep_blob is not None and bytes(packed_grouped) == rep_blob),
                "pack": _pack_summary(packed_grouped.report),
                "verify": _verify_summary(v_grouped),
            }
            add_check(
                "list_of_lists_flat_accepted_and_equal",
                list_ok,
                {"verify_ok": vlist["ok"], "outside": packed_list.report["changed_bytes_outside_writable_records"]},
            )
            add_check(
                "verify_expected_ops_full_95_list_with_n7_frozen",
                v_full_list["ok"] and v_full_list["expected_ops"].get("compared_keys") == TOTAL_OPS,
                {"ok": v_full_list["ok"], "errors": v_full_list["errors"]},
            )
            add_check(
                "grouped_mapping_export_format_pack_verify_ok",
                grouped_ok,
                {
                    "ok": v_grouped["ok"],
                    "compared": v_grouped["expected_ops"].get("compared_keys"),
                    "errors": v_grouped["errors"],
                },
            )
            add_check(
                "select_ops_filters_full_export_to_writable",
                selected_ok,
                {"selected": len(selected_ops), "expected": len(N0_N6_ALL_OPS)},
            )
        except Exception as exc:  # noqa: BLE001
            cases["representative_flat_or_list"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("flat_and_list_of_lists_cases", False, f"{type(exc).__name__}: {exc}")

        # ---------------- (c) writable only N4/N5/N6 subset ----------------
        n456_keys = set(MODE_KEYS["n4n5_n6"])
        n456_mod_keys = [
            (4, 0), (4, 1), (4, 2), (4, 3),
            (5, 0), (5, 2), (5, 5), (5, 6),
            (6, 7), (6, 8), (6, 20), (6, 21), (6, 22), (6, 23), (6, 30),
        ]
        n456_mods = _make_mods(n456_mod_keys, template_ops)
        n456_blob: bytes | None = None
        try:
            packed456 = pack_ops(n456_mods, n456_keys)
            n456_blob = bytes(packed456)
            v456 = verify_candidate(n456_blob, n456_keys, expected_ops=n456_mods)
            protected_n03 = [(ni, oi) for ni in range(4) for oi in range(EXPECTED_GROUP_COUNTS[ni])]
            n03_unchanged = _spans_equal(n456_blob, template_blob, protected_n03)
            changed_keys_actual = sorted(
                (e["ni"], e["oi"]) for e in packed456.report["changed_records"]
            )
            case_ok = (
                packed456.report["ok"] and v456["ok"] and n03_unchanged
                and packed456.report["changed_bytes_outside_writable_records"] == 0
                and changed_keys_actual == sorted(n456_mod_keys)
            )
            cases["n4n5_n6_only"] = {
                "ok": bool(case_ok),
                "writable_key_count": len(n456_keys),
                "changed_record_keys": [[k[0], k[1]] for k in changed_keys_actual],
                "changed_byte_count": packed456.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed456.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(v456["ok"]),
                "n0_n3_spans_identical_to_template": bool(n03_unchanged),
                "pack": _pack_summary(packed456.report),
                "verify": _verify_summary(v456),
            }
            add_check("n4n5_n6_pack_verify_ok", case_ok, {"verify_errors": v456["errors"]})
            add_check("n4n5_n6_n0_n3_protected_unchanged", n03_unchanged)

            # Any non-writable key in ops must be rejected (modified or unchanged).
            mod_n0 = _make_mod_array((0, 0), template_ops)
            bad_ops = dict(n456_mods)
            bad_ops[(0, 0)] = mod_n0
            expect_raises(
                "n456_ops_non_writable_modified_N0",
                lambda: pack_ops(bad_ops, n456_keys),
                NonWritableKeyError,
            )
            bad_ops_unchanged = dict(n456_mods)
            bad_ops_unchanged[(3, 7)] = template_ops[(3, 7)]
            expect_raises(
                "n456_ops_non_writable_unchanged_N3",
                lambda: pack_ops(bad_ops_unchanged, n456_keys),
                NonWritableKeyError,
            )
            # Tampering with protected N0 byte must be caught by verify_candidate.
            if n456_blob is not None:
                tampered = bytearray(n456_blob)
                rec00 = idx[(0, 0)]
                tampered[rec00.data_offset] ^= 0x01
                vt = verify_candidate(bytes(tampered), n456_keys)
                passed = (
                    vt["ok"] is False
                    and vt["changed_bytes_outside_writable_records"] > 0
                    and vt["out_of_writable_changes_zero"] is False
                )
                tamper_tests.append({
                    "name": "n0_record_byte_changed_when_only_n4n5n6_writable",
                    "passed": passed,
                    "actual_ok": vt["ok"],
                    "changed_bytes_outside_writable_records": vt["changed_bytes_outside_writable_records"],
                    "errors": vt["errors"],
                })
                add_check("tamper_n0_record_rejected", passed)
        except Exception as exc:  # noqa: BLE001
            cases["n4n5_n6_only"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("n4n5_n6_case", False, f"{type(exc).__name__}: {exc}")

        # ---------------- N0-N5 only ----------------
        try:
            n0n5_mod_keys = [
                (0, 0), (0, 3), (1, 2), (1, 1), (2, 2), (2, 1),
                (3, 1), (3, 3), (3, 6), (3, 7),
                (4, 0), (4, 2), (5, 0), (5, 5), (5, 6), (5, 15),
            ]
            n0n5_mods = _make_mods(n0n5_mod_keys, template_ops)
            packed_n05 = pack_ops(n0n5_mods, N0_N5_OPS)
            v_n05 = verify_candidate(bytes(packed_n05), N0_N5_OPS, expected_ops=n0n5_mods)
            n6_n7_keys = [(6, oi) for oi in range(38)] + [(7, oi) for oi in range(15)]
            n6_n7_unchanged = _spans_equal(bytes(packed_n05), template_blob, n6_n7_keys)
            case_ok = (
                packed_n05.report["ok"] and v_n05["ok"] and n6_n7_unchanged
                and packed_n05.report["changed_bytes_outside_writable_records"] == 0
            )
            cases["n0n5_only"] = {
                "ok": bool(case_ok),
                "writable_key_count": len(N0_N5_OPS),
                "changed_byte_count": packed_n05.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_n05.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(v_n05["ok"]),
                "n6_n7_spans_identical_to_template": bool(n6_n7_unchanged),
                "pack": _pack_summary(packed_n05.report),
                "verify": _verify_summary(v_n05),
            }
            add_check("n0n5_pack_verify_ok", case_ok, {"verify_errors": v_n05["errors"]})
            add_check("n0n5_n6_n7_protected_unchanged", n6_n7_unchanged)
        except Exception as exc:  # noqa: BLE001
            cases["n0n5_only"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("n0n5_case", False, f"{type(exc).__name__}: {exc}")

        # ---------------- N6 trainable 18 (R1-compatible mode) ----------------
        try:
            n6_mod_keys = [(6, 7), (6, 8), (6, 20), (6, 21), (6, 22), (6, 23), (6, 30)]
            n6_mods = _make_mods(n6_mod_keys, template_ops)
            packed_n6 = pack_ops(n6_mods, N6_TRAINABLE_18)
            v_n6 = verify_candidate(bytes(packed_n6), N6_TRAINABLE_18, expected_ops=n6_mods)
            n0_n5_keys = [(ni, oi) for ni in range(6) for oi in range(EXPECTED_GROUP_COUNTS[ni])]
            n0_n5_unchanged = _spans_equal(bytes(packed_n6), template_blob, n0_n5_keys)
            case_ok = (
                packed_n6.report["ok"] and v_n6["ok"] and n0_n5_unchanged
                and packed_n6.report["changed_bytes_outside_writable_records"] == 0
            )
            cases["n6_18_only"] = {
                "ok": bool(case_ok),
                "writable_key_count": len(N6_TRAINABLE_18),
                "changed_byte_count": packed_n6.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_n6.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(v_n6["ok"]),
                "n0_n5_spans_identical_to_template": bool(n0_n5_unchanged),
                "pack": _pack_summary(packed_n6.report),
                "verify": _verify_summary(v_n6),
            }
            add_check("n6_18_pack_verify_ok", case_ok, {"verify_errors": v_n6["errors"]})
            add_check("n6_18_n0_n5_protected_unchanged", n0_n5_unchanged)
        except Exception as exc:  # noqa: BLE001
            cases["n6_18_only"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("n6_18_case", False, f"{type(exc).__name__}: {exc}")

        # ---------------- r2_stage74 mode all_n0n6 (72 ops) ----------------
        try:
            mode_all_keys = set(MODE_KEYS["all_n0n6"])
            mode_all_mod_keys = [
                (0, 0), (2, 2), (3, 1), (4, 0), (5, 5),
                (6, 0), (6, 7), (6, 18), (6, 20), (6, 22), (6, 27), (6, 30), (6, 37),
            ]
            mode_all_mods = _make_mods(mode_all_mod_keys, template_ops)
            packed_ma = pack_ops(mode_all_mods, mode_all_keys)
            v_ma = verify_candidate(bytes(packed_ma), mode_all_keys, expected_ops=mode_all_mods)
            excluded = (ANGLE_OPS | DROPPED_OPS)
            excluded_unchanged = _spans_equal(bytes(packed_ma), template_blob, excluded | {(7, 0), (7, 1)})
            case_ok = (
                packed_ma.report["ok"] and v_ma["ok"] and excluded_unchanged
                and packed_ma.report["changed_bytes_outside_writable_records"] == 0
            )
            cases["mode_all_n0n6_72"] = {
                "ok": bool(case_ok),
                "writable_key_count": len(mode_all_keys),
                "changed_byte_count": packed_ma.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_ma.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(v_ma["ok"]),
                "angle_and_dropped_unchanged": bool(excluded_unchanged),
                "pack": _pack_summary(packed_ma.report),
                "verify": _verify_summary(v_ma),
            }
            add_check("mode_all_n0n6_72_pack_verify_ok", case_ok, {"verify_errors": v_ma["errors"]})
            add_check("mode_all_n0n6_72_excluded_ops_unchanged", excluded_unchanged)
        except Exception as exc:  # noqa: BLE001
            cases["mode_all_n0n6_72"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("mode_all_n0n6_72_case", False, f"{type(exc).__name__}: {exc}")

        # ---------------- N7 explicit allow flag ----------------
        try:
            n7_keys = {(6, 22), (7, 0), (7, 3)}
            n7_mods = _make_mods(sorted(n7_keys), template_ops)
            expect_raises(
                "n7_case_pack_without_allow_flag",
                lambda: pack_ops(n7_mods, n7_keys),
                Nested7NotWritableError,
            )
            expect_raises(
                "n7_case_verify_without_allow_flag",
                lambda: verify_candidate(template_blob, n7_keys),
                Nested7NotWritableError,
            )
            packed_n7 = pack_ops(n7_mods, n7_keys, allow_nested7=True)
            v_n7 = verify_candidate(bytes(packed_n7), n7_keys, expected_ops=n7_mods, allow_nested7=True)
            protected_other = [
                k for k in idx if k not in n7_keys
            ]
            others_unchanged = _spans_equal(bytes(packed_n7), template_blob, protected_other)
            case_ok = (
                packed_n7.report["ok"] and v_n7["ok"] and others_unchanged
                and packed_n7.report["changed_bytes_outside_writable_records"] == 0
            )
            cases["n7_explicit_allow"] = {
                "ok": bool(case_ok),
                "writable_key_count": len(n7_keys),
                "changed_byte_count": packed_n7.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_n7.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(v_n7["ok"]),
                "other_ops_unchanged": bool(others_unchanged),
                "pack": _pack_summary(packed_n7.report),
                "verify": _verify_summary(v_n7),
            }
            add_check("n7_allow_flag_pack_verify_ok", case_ok, {"verify_errors": v_n7["errors"]})
            add_check("n7_allow_flag_other_ops_unchanged", others_unchanged)
        except Exception as exc:  # noqa: BLE001
            cases["n7_explicit_allow"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("n7_case", False, f"{type(exc).__name__}: {exc}")

        # ---------------- empty writable set ----------------
        try:
            packed_empty = pack_ops({}, set())
            v_empty = verify_candidate(bytes(packed_empty), set(), expected_ops={})
            case_ok = (
                bytes(packed_empty) == template_blob
                and packed_empty.report["changed_byte_count"] == 0
                and v_empty["ok"]
            )
            cases["empty_writable_set"] = {
                "ok": bool(case_ok),
                "writable_key_count": 0,
                "changed_byte_count": packed_empty.report["changed_byte_count"],
                "changed_bytes_outside_writable_records":
                    packed_empty.report["changed_bytes_outside_writable_records"],
                "verify_ok": bool(v_empty["ok"]),
                "equals_template": bytes(packed_empty) == template_blob,
            }
            add_check("empty_writable_set_returns_template", case_ok)
        except Exception as exc:  # noqa: BLE001
            cases["empty_writable_set"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()
            }
            add_check("empty_writable_set", False, f"{type(exc).__name__}: {exc}")

        # ---------------- (d) error inputs ----------------
        try:
            # Wrong dtype
            expect_raises(
                "wrong_dtype_float32",
                lambda: pack_ops({(6, 7): template_ops[(6, 7)].astype(np.float32)}, N0_N6_ALL_OPS),
                OpDTypeError,
            )
            expect_raises(
                "wrong_dtype_int32",
                lambda: pack_ops({(6, 7): template_ops[(6, 7)].astype(np.int32)}, N0_N6_ALL_OPS),
                OpDTypeError,
            )
            expect_raises(
                "wrong_dtype_uint16",
                lambda: pack_ops({(6, 7): template_ops[(6, 7)].astype(np.uint16)}, N0_N6_ALL_OPS),
                OpDTypeError,
            )
            # Wrong shape (same total size, transposed/reshaped)
            expect_raises(
                "wrong_shape_same_size_2d",
                lambda: pack_ops({(6, 7): template_ops[(6, 7)].reshape(2, -1)}, N0_N6_ALL_OPS),
                OpArrayError,
            )
            expect_raises(
                "wrong_shape_transposed",
                lambda: pack_ops({(6, 7): template_ops[(6, 7)].reshape(30, 12, 8, 5)}, N0_N6_ALL_OPS),
                OpArrayError,
            )
            # Canonical stripped conv shape must be rejected (span mismatch).
            expect_raises(
                "wrong_shape_canonical_stripped_conv5",
                lambda: pack_ops({(6, 7): template_ops[(6, 7)][:, :, :, :5].copy()}, N0_N6_ALL_OPS),
                OpArrayError,
            )
            # Oversize/undersize arrays exceed the record span.
            expect_raises(
                "oversize_span_bias_plus_one",
                lambda: pack_ops(
                    {(6, 8): np.zeros(template_ops[(6, 8)].size + 1, dtype=np.int16)}, N0_N6_ALL_OPS
                ),
                OpArrayError,
            )
            expect_raises(
                "undersize_span_bias_minus_one",
                lambda: pack_ops(
                    {(6, 8): template_ops[(6, 8)].reshape(-1)[:-1].copy()}, N0_N6_ALL_OPS
                ),
                OpArrayError,
            )
            # Non-ndarray input
            expect_raises(
                "non_ndarray_python_list",
                lambda: pack_ops({(6, 22): template_ops[(6, 22)].tolist()}, N0_N6_ALL_OPS),
                OpArrayError,
            )
            # Non-writable key (modified or unchanged) with only N6 writable.
            expect_raises(
                "non_writable_key_modified_N0",
                lambda: pack_ops({(0, 0): _make_mod_array((0, 0), template_ops)}, N6_TRAINABLE_18),
                NonWritableKeyError,
            )
            expect_raises(
                "non_writable_key_unchanged_N5",
                lambda: pack_ops({(5, 5): template_ops[(5, 5)]}, N6_TRAINABLE_18),
                NonWritableKeyError,
            )
            # Unknown/invalid keys
            expect_raises(
                "invalid_writable_key_unknown",
                lambda: pack_ops({}, {(6, 38)}),
                InvalidKeyError,
            )
            expect_raises(
                "invalid_ops_key_string",
                lambda: pack_ops({"6:7": template_ops[(6, 7)]}, N0_N6_ALL_OPS),
                InvalidKeyError,
            )
            expect_raises(
                "writable_keys_single_pair_instead_of_set",
                lambda: pack_ops({}, (6, 7)),
                WritableKeysError,
            )
            expect_raises(
                "bad_writable_key_string",
                lambda: pack_ops({}, {"6:7"}),
                InvalidKeyError,
            )
            # N7 without allow flag
            expect_raises(
                "n7_writable_without_allow_flag_pack",
                lambda: pack_ops({(7, 0): template_ops[(7, 0)]}, {(7, 0)}),
                Nested7NotWritableError,
            )
            expect_raises(
                "n7_writable_without_allow_flag_verify",
                lambda: verify_candidate(template_blob, {(7, 0)}),
                Nested7NotWritableError,
            )
            # Nonzero padding lanes
            bad_bias = template_ops[(6, 8)].reshape(-1).copy()
            pad_indices = np.flatnonzero(idx[(6, 8)].padding_mask)
            bad_bias[pad_indices[0]] = 7
            expect_raises(
                "nonzero_padding_bias_6_8",
                lambda: pack_ops({(6, 8): bad_bias.reshape(template_ops[(6, 8)].shape)}, N0_N6_ALL_OPS),
                PaddingError,
            )
            bad_conv1x1 = template_ops[(6, 0)].reshape(-1).copy()
            bad_conv1x1[0] = 5  # first real lane is fine; use a padding lane below
            pad_idx_60 = np.flatnonzero(idx[(6, 0)].padding_mask)
            bad_conv1x1[pad_idx_60[-1]] = 5
            expect_raises(
                "nonzero_padding_conv1x1_6_0",
                lambda: pack_ops(
                    {(6, 0): bad_conv1x1.reshape(template_ops[(6, 0)].shape)}, N0_N6_ALL_OPS
                ),
                PaddingError,
            )
            bad_fc = template_ops[(6, 20)].reshape(-1).copy()
            pad_idx_620 = np.flatnonzero(idx[(6, 20)].padding_mask)
            bad_fc[pad_idx_620[-1]] = 1
            expect_raises(
                "nonzero_padding_conv3_fc1350_6_20",
                lambda: pack_ops({(6, 20): bad_fc.reshape(template_ops[(6, 20)].shape)}, N0_N6_ALL_OPS),
                PaddingError,
            )
            # List-of-lists structural errors
            extra_group0: list[np.ndarray] = [
                template_ops[(0, oi)].reshape(-1) for oi in range(6)
            ] + [template_ops[(0, 0)].reshape(-1)]
            expect_raises(
                "list_of_lists_extra_op_entry",
                lambda: pack_ops([extra_group0], N0_N6_ALL_OPS),
                OpArrayError,
            )
            expect_raises(
                "list_of_lists_unknown_group_index",
                lambda: pack_ops([[], [], [], [], [], [], [], [], []], set()),
                OpArrayError,
            )
            full_grouped_template = {
                ni: [
                    template_ops[(ni, oi)].reshape(-1)
                    for oi in range(EXPECTED_GROUP_COUNTS[ni])
                ]
                for ni in range(8)
            }
            expect_raises(
                "r1_export_grouped_mapping_including_frozen_n7_rejected",
                lambda: pack_ops(full_grouped_template, N0_N6_ALL_OPS),
                NonWritableKeyError,
            )
        except Exception as exc:  # noqa: BLE001
            add_check("error_tests_block", False, f"{type(exc).__name__}: {exc}")

        # ---------------- tamper / verify robustness tests ----------------
        try:
            if rep_blob is not None:
                # Protected gap byte (outside every record data span, offset 0).
                gap = bytearray(rep_blob)
                gap[0] ^= 0x01
                vt = verify_candidate(bytes(gap), N0_N6_ALL_OPS)
                passed = (
                    vt["ok"] is False
                    and vt["changed_bytes_outside_writable_records"] == 1
                    and vt["out_of_writable_changes_zero"] is False
                )
                tamper_tests.append({
                    "name": "protected_gap_byte_offset_0",
                    "passed": passed,
                    "actual_ok": vt["ok"],
                    "changed_bytes_outside_writable_records": vt["changed_bytes_outside_writable_records"],
                    "errors": vt["errors"],
                })
                add_check("tamper_protected_gap_rejected", passed)

                # Writable padding lane tamper (inside writable record but padding).
                pad = bytearray(rep_blob)
                rec68 = idx[(6, 8)]
                pad_lane = int(np.flatnonzero(rec68.padding_mask)[0])
                pad[rec68.data_offset + pad_lane * 2] ^= 0x01
                vt = verify_candidate(bytes(pad), N0_N6_ALL_OPS)
                passed = (
                    vt["ok"] is False
                    and vt["changed_bytes_outside_writable_records"] == 0
                    and vt["padding_changed_lanes"] >= 1
                    and any(v["ni"] == 6 and v["oi"] == 8 for v in vt["padding_violations"])
                )
                tamper_tests.append({
                    "name": "writable_record_padding_lane_changed",
                    "passed": passed,
                    "actual_ok": vt["ok"],
                    "changed_bytes_outside_writable_records": vt["changed_bytes_outside_writable_records"],
                    "padding_changed_lanes": vt["padding_changed_lanes"],
                    "padding_violations": vt["padding_violations"],
                    "errors": vt["errors"],
                })
                add_check("tamper_writable_padding_rejected", passed)

                # Expected mismatch on one modified key.
                exp_bad = dict(rep_mods)
                exp_bad[(6, 7)] = template_ops[(6, 7)]
                vt = verify_candidate(rep_blob, N0_N6_ALL_OPS, expected_ops=exp_bad)
                passed = (
                    vt["ok"] is False
                    and vt["changed_bytes_outside_writable_records"] == 0
                    and vt["padding_changed_lanes"] == 0
                    and [6, 7] in vt["expected_mismatch_keys"]
                )
                tamper_tests.append({
                    "name": "expected_ops_mismatch_one_key",
                    "passed": passed,
                    "actual_ok": vt["ok"],
                    "expected_mismatch_keys": vt["expected_mismatch_keys"],
                    "errors": vt["errors"],
                })
                add_check("verify_expected_mismatch_reported", passed)

                # Truncated / extra byte candidates return ok=False (no exception).
                vshort = verify_candidate(rep_blob[:-1], N0_N6_ALL_OPS)
                voor = verify_candidate(rep_blob + b"\x00", N0_N6_ALL_OPS)
                passed = (
                    vshort["ok"] is False and vshort.get("size_ok") is False
                    and voor["ok"] is False and voor.get("size_ok") is False
                )
                tamper_tests.append({
                    "name": "candidate_wrong_size_short_or_long",
                    "passed": passed,
                    "short": {"ok": vshort["ok"], "size_ok": vshort.get("size_ok"), "errors": vshort["errors"]},
                    "long": {"ok": voor["ok"], "size_ok": voor.get("size_ok"), "errors": voor["errors"]},
                })
                add_check("verify_wrong_size_reported_not_raised", passed)

                # Expected ops containing a changed non-writable key: reported as mismatch.
                if n456_blob is not None:
                    exp_bad456 = dict(n456_mods)
                    exp_bad456[(0, 0)] = _make_mod_array((0, 0), template_ops)
                    vt = verify_candidate(n456_blob, n456_keys, expected_ops=exp_bad456)
                    passed = (
                        vt["ok"] is False
                        and vt["changed_bytes_outside_writable_records"] == 0
                        and [0, 0] in vt["expected_mismatch_keys"]
                    )
                    tamper_tests.append({
                        "name": "expected_non_writable_key_changed_is_mismatch",
                        "passed": passed,
                        "actual_ok": vt["ok"],
                        "expected_mismatch_keys": vt["expected_mismatch_keys"],
                        "errors": vt["errors"],
                    })
                    add_check("verify_expected_nonwritable_changed_mismatch", passed)
        except Exception as exc:  # noqa: BLE001
            add_check("tamper_tests_block", False, f"{type(exc).__name__}: {exc}")

    except Exception as exc:  # noqa: BLE001
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
        report["fatal_traceback"] = traceback.format_exc()
        add_check("fatal_setup", False, f"{type(exc).__name__}: {exc}")

    # ---------------- finalize & write reports ----------------
    report["checks"] = checks
    passed = sum(1 for c in checks if c.get("ok"))
    failed = len(checks) - passed
    report["summary"] = {
        "checks_total": len(checks),
        "checks_passed": passed,
        "checks_failed": failed,
        "error_tests_total": len(error_tests),
        "error_tests_passed": sum(1 for e in error_tests if e.get("passed")),
        "tamper_tests_total": len(tamper_tests),
        "tamper_tests_passed": sum(1 for t in tamper_tests if t.get("passed")),
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    report["ok"] = failed == 0 and report.get("fatal_error") is None and bool(checks)
    report["report_paths"] = {"json": str(report_json_path), "txt": str(report_txt_path)}

    out_json = Path(report_json_path)
    out_txt = Path(report_txt_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    out_txt.write_text(_build_selftest_txt(report), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _reconfigure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _cmd_selftest() -> int:
    report = run_selftest()
    summary = report["summary"]
    print(
        f"selftest {'OK' if report['ok'] else 'FAILED'}: "
        f"checks {summary['checks_passed']}/{summary['checks_total']}, "
        f"error_tests {summary['error_tests_passed']}/{summary['error_tests_total']}, "
        f"tamper_tests {summary['tamper_tests_passed']}/{summary['tamper_tests_total']}"
    )
    print(f"wrote {REPORT_JSON_PATH}")
    print(f"wrote {REPORT_TXT_PATH}")
    return 0 if report["ok"] else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        raw_keys = parse_writable_spec(args.writable_from)
        report = verify_candidate(
            args.candidate,
            raw_keys,
            template_path=args.template,
            allow_nested7=args.allow_nested7,
        )
        report["writable_from"] = args.writable_from
        report["candidate_arg"] = args.candidate
        text = json.dumps(report, ensure_ascii=False, indent=2, default=_json_default) + "\n"
        if args.json_out:
            p = Path(args.json_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        sys.stdout.write(text)
        return 0 if report.get("ok") else 1
    except Exception as exc:  # noqa: BLE001
        err = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "candidate": args.candidate,
            "writable_from": args.writable_from,
        }
        sys.stdout.write(json.dumps(err, ensure_ascii=False, indent=2) + "\n")
        return 2


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="r2_pack.py",
        description="R2 strict packer/verifier for sa_aed.bin N0-N6 op records.",
    )
    ap.add_argument("--selftest", action="store_true", help="run full selftest and write reports")
    ap.add_argument("--verify", action="store_true", help="verify a candidate bin")
    ap.add_argument("--candidate", help="candidate sa_aed.bin path (with --verify)")
    ap.add_argument(
        "--writable-from",
        help=(
            "writable spec: JSON file, mode name (n6_18/n4n5_n6/n0n5_n6/all_n0n6), "
            "or inline spec like 4,5,6 or 6:7,6:8 or N0-N6"
        ),
    )
    ap.add_argument("--allow-nested7", action="store_true", help="explicitly allow N7 writable keys")
    ap.add_argument("--template", default=str(TEMPLATE_PATH), help="template sa_aed.bin path")
    ap.add_argument("--json-out", help="optional path to also write the verify JSON report")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    _reconfigure_stdout()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.selftest:
        return _cmd_selftest()
    if args.verify:
        if not args.candidate:
            ap.error("--verify requires --candidate")
        if not args.writable_from:
            ap.error("--verify requires --writable-from")
        return _cmd_verify(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
