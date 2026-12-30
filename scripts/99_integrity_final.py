#!/usr/bin/env python3
"""Final R3 read-only integrity check against integrity_before.json."""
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


def file_rec(p: Path) -> dict:
    h = hashlib.sha256(); m = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk); m.update(chunk)
    return {"path": str(p), "size": p.stat().st_size, "sha256": h.hexdigest().upper(), "md5": m.hexdigest()}


def _check(item):
    path_s, rec = item
    p = Path(path_s)
    if not p.exists():
        return ("missing", path_s, rec, None)
    now = file_rec(p)
    if now["sha256"] != rec["sha256"] or now["size"] != rec["size"]:
        return ("mismatch", path_s, rec, now)
    return ("ok", path_s, rec, now)


def main() -> int:
    before = json.loads((R3 / "reports" / "integrity_before.json").read_text(encoding="utf-8"))
    items = list(before["files"].items())
    if len(items) > 2000:
        # avoid huge thread bursts; bounded executor
        pass
    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(_check, items))
    missing = [p for st, p, _, _ in results if st == "missing"]
    mismatches = [{"path": p, "before": b, "after": a} for st, p, b, a in results if st == "mismatch"]
    known = set(before["files"].keys())
    new_r1, new_r2 = [], []
    for base, out in ((R1, new_r1), (R2, new_r2)):
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and str(p) not in known:
                out.append(str(p))
    payload = {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "files_checked": len(results),
        "files_expected": len(before["files"]),
        "missing": missing,
        "mismatches": mismatches,
        "new_files_in_r1_workspace": new_r1,
        "new_files_in_r2_workspace": new_r2,
        "all_protected_unchanged": (not missing and not mismatches and not new_r1 and not new_r2),
    }
    out = R3 / "reports" / "integrity_after.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("files_checked", "files_expected", "missing", "mismatches",
                                               "new_files_in_r1_workspace", "new_files_in_r2_workspace",
                                               "all_protected_unchanged")}, ensure_ascii=False))
    return 0 if payload["all_protected_unchanged"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
