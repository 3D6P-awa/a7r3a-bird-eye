#!/usr/bin/env python3
"""Mount a candidate in RAM (bind over /usr/sabin/sa_aed.bin) and install aed_sync9.

Never writes Flash. candidate=factory mounts nothing and only installs the hook.
"""
from __future__ import annotations

import argparse
import io
import sys
from datetime import datetime
from pathlib import Path

from cam_common import (C1, CAP_SRC, CANDIDATES, ORIGINAL_BIN, ORIGINAL_MD5,
                        open_camera, close_camera, shell, upload, md5_bytes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", choices=["factory", "c0", "c1", "marker"], required=True)
    ap.add_argument("--dmesg-out", type=Path, default=C1 / "r9_sync_dmesg.txt")
    args = ap.parse_args()
    dr, driver = open_camera()
    try:
        dev = dr.ensure_service_terminal(driver, force=False)
        backend = dr.SenserPlatformBackend(dr.SonySenserCamera(dev))
        sh = lambda c, t=40: shell(dr, dev, c, t)
        print(sh("busybox date; busybox md5sum /usr/sabin/sa_aed.bin; busybox grep -F sa_aed /proc/mounts; echo G=$?; cat /proc/modules | busybox grep -E 'aed_sync|r9_'; echo MOD=$?"))
        mods_before = sh("cat /proc/modules | busybox grep -E 'aed_sync|r9_'; echo MOD=$?")
        if "aed_sync8" in mods_before:
            raise SystemExit("aed_sync8 is already loaded; reboot the camera to clear the old hook first")
        already9 = "aed_sync9" in mods_before

        if args.candidate == "factory":
            print(sh("busybox umount /usr/sabin/sa_aed.bin 2>/dev/null; echo U1=$?; busybox umount /tmp_bt 2>/dev/null; echo U2=$?; busybox md5sum /usr/sabin/sa_aed.bin; busybox grep -F sa_aed /proc/mounts; echo G=$?"))
            if ORIGINAL_MD5 not in sh("busybox md5sum /usr/sabin/sa_aed.bin"):
                raise SystemExit("factory md5 mismatch after unmount")
        else:
            info = CANDIDATES[args.candidate]
            data = Path(info["bin"]).read_bytes()
            if len(data) != 1080708 or md5_bytes(data) != info["md5"]:
                raise SystemExit(f"candidate {args.candidate} bad size/md5: {len(data)} {md5_bytes(data)}")
            print(sh("busybox umount /usr/sabin/sa_aed.bin 2>/dev/null; echo U1=$?; busybox grep -q ' /tmp_bt ' /proc/mounts || busybox mount -t tmpfs -o size=16m tmpfs /tmp_bt; echo M=$?"))
            backend.writeFile("/tmp_bt/sa_aed.bin", io.BytesIO(data))
            print(sh("busybox chmod 644 /tmp_bt/sa_aed.bin; busybox chown 57285:1000 /tmp_bt/sa_aed.bin; busybox md5sum /tmp_bt/sa_aed.bin; busybox touch -t 202103230000 /tmp_bt/sa_aed.bin"))
            if info["md5"] not in sh("busybox md5sum /tmp_bt/sa_aed.bin"):
                raise SystemExit("uploaded candidate md5 mismatch")
            print(sh("busybox mount -o bind /tmp_bt/sa_aed.bin /usr/sabin/sa_aed.bin; echo B=$?; busybox grep -F sa_aed /proc/mounts; busybox md5sum /usr/sabin/sa_aed.bin"))

        print(sh("busybox grep -q ' /tmp_bt ' /proc/mounts || busybox mount -t tmpfs -o size=16m tmpfs /tmp_bt; echo M=$?"))
        if not already9:
            ko = (CAP_SRC / "aed_sync9.ko").read_bytes()
            upload(backend, sh, "/tmp_bt/aed_sync9.ko", ko)
            sh("busybox dmesg -c >/dev/null 2>&1")
            print(sh("/bin/busybox insmod /tmp_bt/aed_sync9.ko 2>&1; echo INS=$?"))
            dm = sh("busybox dmesg")
            args.dmesg_out.write_text(dm, encoding="utf-8")
            print("--- aed_sync9 dmesg ---")
            print("\n".join([ln for ln in dm.splitlines() if "aed_sync9" in ln or "aed_sync8" in ln]))
            if "aed_sync9: apply=0" not in dm:
                raise SystemExit("aed_sync9 did not apply; see dmesg above")
        else:
            print("aed_sync9 already loaded; kept existing hook and skipped insmod")
        print("SETUP_OK", args.candidate, "dmesg=", args.dmesg_out, "time=", datetime.now().isoformat(timespec="seconds"))
        print(sh("busybox md5sum /usr/sabin/sa_aed.bin; busybox grep -F sa_aed /proc/mounts; cat /proc/modules | busybox grep aed_sync9; echo MOD=$?"))
        return 0
    finally:
        close_camera(driver)


if __name__ == "__main__":
    raise SystemExit(main())
