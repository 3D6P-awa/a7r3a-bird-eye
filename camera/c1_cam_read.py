#!/usr/bin/env python3
"""Read aed_sync9 metadata + full b0 frame through /dev/mem, parse, and compare PC models."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from cam_common import C1, CAP_SRC, build_modules, open_camera, close_camera, shell, upload, read_remote


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dmesg", type=Path, default=C1 / "r9_sync_dmesg.txt")
    ap.add_argument("--outdir", type=Path, default=C1 / "r9_capture")
    ap.add_argument("--tag", default="cap")
    ap.add_argument("--no-compare", action="store_true")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    # Rebuild the reader from the saved same-boot address line before connecting.
    build_modules(args.dmesg, ["r9_read"])

    dr, driver = open_camera()
    try:
        dev = dr.ensure_service_terminal(driver, force=False)
        backend = dr.SenserPlatformBackend(dr.SonySenserCamera(dev))
        sh = lambda c, t=30: shell(dr, dev, c, t)
        mods = sh("cat /proc/modules | busybox grep -E 'aed_sync9|r9_read'; echo MOD=$?")
        print(mods)
        if "aed_sync9" not in mods:
            raise SystemExit("aed_sync9 is not loaded (camera likely rebooted); rerun setup + arm")
        print(sh("busybox md5sum /usr/sabin/sa_aed.bin; busybox grep -F sa_aed /proc/mounts; echo G=$?"))
        sh("busybox rmmod r9_read 2>/dev/null; true")
        upload(backend, sh, "/tmp_bt/r9_read.ko", (CAP_SRC / "r9_read.ko").read_bytes())
        sh("busybox dmesg -c >/dev/null 2>&1")
        print(sh("/bin/busybox insmod /tmp_bt/r9_read.ko 2>&1; echo RD=$?"))
        dm = sh("busybox dmesg")
        (args.outdir / "read_dmesg.txt").write_text(dm, encoding="utf-8")
        m_meta = re.search(r"r9read: meta idx=0 pa=([0-9a-f]+) len=(\d+)", dm)
        frame_lines = re.findall(r"r9read: frame idx=(\d+) pa=([0-9a-f]+) len=(\d+) off=(\d+)", dm)
        if not m_meta or len(frame_lines) < 5:
            print(dm[-4000:])
            raise SystemExit("r9_read dmesg chunks missing")

        def fetch(pa: int, size: int) -> bytes:
            aligned = pa & ~511
            off = pa - aligned
            cnt = (off + size + 511) // 512
            print(sh(f"/bin/busybox dd if=/dev/mem of=/tmp_bt/r9part.bin bs=512 skip={aligned // 512} count={cnt} 2>/dev/null; echo DD=$?"))
            raw = read_remote(backend, sh, "/tmp_bt/r9part.bin")
            sh("/bin/busybox rm -f /tmp_bt/r9part.bin")
            if len(raw) < off + size:
                raise RuntimeError(f"short /dev/mem read: got {len(raw)}, need {off + size}")
            return raw[off:off + size]

        meta_pa, meta_len = int(m_meta.group(1), 16), int(m_meta.group(2))
        meta = fetch(meta_pa, meta_len)
        (args.outdir / "r9_meta.bin").write_bytes(meta)
        frame = bytearray()
        for idx_s, pa_s, len_s, off_s in sorted(frame_lines, key=lambda x: int(x[0])):
            idx, pa, ln, off = int(idx_s), int(pa_s, 16), int(len_s), int(off_s)
            if off != len(frame):
                raise RuntimeError(f"frame chunk gap: off={off}, assembled={len(frame)}")
            frame.extend(fetch(pa, ln))
        (args.outdir / "r9_frame.bin").write_bytes(bytes(frame))
        sh("/bin/busybox rmmod r9_read 2>&1; echo RMRD=$?")

        py = sys.executable
        r = subprocess.run([py, str(C1 / "scripts" / "r9_parse_capture.py"),
                            "--meta", str(args.outdir / "r9_meta.bin"),
                            "--frame", str(args.outdir / "r9_frame.bin"),
                            "--out-json", str(args.outdir / "capture_parsed.json")],
                           capture_output=True, text=True)
        print(r.stdout[-6000:])
        if r.returncode != 0:
            print(r.stderr[-3000:])
            return r.returncode
        if not args.no_compare and '"status": "OK"' in r.stdout:
            rr = subprocess.run([py, str(C1 / "scripts" / "c1_compare_capture.py"),
                                 "--capture-dir", str(args.outdir), "--tag", args.tag],
                                capture_output=True, text=True)
            print(rr.stdout[-6000:])
            if rr.returncode != 0:
                print(rr.stderr[-3000:])
                return rr.returncode
        return 0
    finally:
        close_camera(driver)


if __name__ == "__main__":
    raise SystemExit(main())
