#!/usr/bin/env python3
"""Build r9_rearm/r9_read from the live aed_sync9 address line, arm capture, exit terminal."""
from __future__ import annotations

import argparse
from pathlib import Path

from cam_common import C1, CAP_SRC, build_modules, open_camera, close_camera, shell, upload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dmesg", type=Path, default=C1 / "r9_sync_dmesg.txt")
    args = ap.parse_args()
    dr, driver = open_camera()
    try:
        dev = dr.ensure_service_terminal(driver, force=False)
        backend = dr.SenserPlatformBackend(dr.SonySenserCamera(dev))
        sh = lambda c, t=30: shell(dr, dev, c, t)
        mods = sh("cat /proc/modules | busybox grep aed_sync9; echo MOD=$?")
        print(mods)
        if "aed_sync9" not in mods:
            raise SystemExit("aed_sync9 is not loaded; camera rebooted? rerun c1_cam_setup.py")
        dm = sh("busybox dmesg | busybox grep 'aed_sync9:' | busybox tail -n 2")
        if "aed_sync9: apply=0" in dm:
            args.dmesg.write_text(dm, encoding="utf-8")
        elif not args.dmesg.exists():
            raise SystemExit("no live aed_sync9 dmesg line and no saved dmesg file")
        build_modules(args.dmesg, ["r9_rearm", "r9_read"])
        upload(backend, sh, "/tmp_bt/r9_rearm.ko", (CAP_SRC / "r9_rearm.ko").read_bytes())
        sh("busybox dmesg -c >/dev/null 2>&1")
        # init_module returns -1 after writing arm/cap_info, so insmod reports an error by design.
        print(sh("/bin/busybox insmod /tmp_bt/r9_rearm.ko 2>&1; echo REARM_RC=$?"))
        print(sh("busybox dmesg | busybox grep r9_rearm"))
        try:
            dr.SonySenserCamera(dev).setTerminalEnable(False)
            print("terminal disabled")
        except Exception as exc:
            print("terminal off err", repr(exc)[:200])
        print("ARMED_OK - unplug USB, show bird fullscreen, wait a few seconds, replug USB, then run c1_cam_read.py")
        return 0
    finally:
        close_camera(driver)


if __name__ == "__main__":
    raise SystemExit(main())
