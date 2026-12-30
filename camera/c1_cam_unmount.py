#!/usr/bin/env python3
"""Unmount RAM candidate overlays, verify factory MD5, exit terminal (hook stays until reboot)."""
from __future__ import annotations

from cam_common import ORIGINAL_MD5, open_camera, close_camera, shell


def main() -> int:
    dr, driver = open_camera()
    try:
        dev = dr.ensure_service_terminal(driver, force=False)
        sh = lambda c, t=25: shell(dr, dev, c, t)
        print(sh("busybox umount /usr/sabin/sa_aed.bin 2>/dev/null; echo U1=$?"))
        print(sh("busybox umount /tmp_bt 2>/dev/null; echo U2=$?"))
        print(sh("busybox grep -F sa_aed /proc/mounts; echo G=$?"))
        md5 = sh("busybox md5sum /usr/sabin/sa_aed.bin")
        print(md5)
        print("FACTORY_MD5_OK" if ORIGINAL_MD5 in md5 else "FACTORY_MD5_BAD")
        try:
            dr.SonySenserCamera(dev).setTerminalEnable(False)
            print("terminal disabled")
        except Exception as exc:
            print("terminal off:", repr(exc)[:120])
        return 0 if ORIGINAL_MD5 in md5 else 1
    finally:
        close_camera(driver)


if __name__ == "__main__":
    raise SystemExit(main())
