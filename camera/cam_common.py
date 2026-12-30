"""Shared camera/USB helpers for C1 RAM-only tests (Never writes Flash)."""
from __future__ import annotations

import contextlib
import hashlib
import os
import subprocess
import sys
from pathlib import Path

# Repo-local path convention: the repo root IS the C1 working directory
# (the parent of camera/). External dependencies can be overridden:
#   A7R3A_ROOT        -- base dir holding a7r3a-research/ (default E:\Agent)
#   A7R3A_MENU_PROJ   -- A7R3A-expanded-menu project (provides deploy_ram/USB stack)
#   A7R3A_FACTORY_BIN -- your own factory sa_aed.bin copy (not shipped here)
ROOT = Path(os.environ.get("A7R3A_ROOT", r"E:\Agent"))
C1 = Path(__file__).resolve().parent.parent
CAP_SRC = C1 / "cap_src"
PROJ = Path(os.environ.get(
    "A7R3A_MENU_PROJ",
    str(ROOT / "a7r3a-research" / "menu-migration" / "vendor" / "src-v1.32" / "A7R3A-expanded-menu-1.32"),
))
for _p in (PROJ / ".toolchain", PROJ / "host", PROJ / "host" / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ORIGINAL_MD5 = "4c22de8c53b0a77f63e843bd7675f401"
ORIGINAL_BIN = Path(os.environ.get(
    "A7R3A_FACTORY_BIN",
    str(ROOT / "a7r3a-research" / "n15_extracted" / "sabin" / "sa_aed.bin"),
))
CANDIDATES = {
    "c0": {"bin": C1 / "candidates" / "bird_eye_stage74_r4b_ep02.bin",
           "md5": "7e2d75179a3c100561ecf0922709a87a"},
    "c1": {"bin": C1 / "candidates" / "bird_eye_stage74_c1_full_ep12.bin",
           "md5": "b2d8b610d93e7c69cfa83e1bd9406e3f"},
    "marker": {"bin": C1 / "candidates" / "bird_eye_stage74_c1_marker.bin",
               "md5": "6be9a172339c4bd60655d69de8a5d4fa"},
}


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def open_camera():
    import deploy_ram as dr
    driver = dr.open_usb_drivers()
    # UsbDriverList only opens its libusb/PMCA sub-contexts in __enter__().
    driver.__enter__()
    return dr, driver


def close_camera(driver) -> None:
    try:
        driver.__exit__(None, None, None)
    except Exception:
        pass


def shell(dr, dev, cmd: str, timeout: int = 30) -> str:
    try:
        out = dr.shell_command(dev, cmd, timeout=timeout)
        return out if isinstance(out, str) else str(out)
    except Exception as exc:
        return f"[shell error] {type(exc).__name__}: {exc}"


def upload(backend, sh, remote: str, data: bytes) -> None:
    import deploy_ram as dr
    dr.upload_tmpbt(backend, sh, remote, data)


def read_remote(backend, sh, remote: str) -> bytes:
    import deploy_ram as dr
    return dr.read_camera_file_verified(backend, sh, remote)


def build_modules(dmesg_path: Path, names: list[str]) -> None:
    dmesg_path = Path(dmesg_path)
    py = sys.executable
    r = subprocess.run([py, str(CAP_SRC / "mk_r9_tools.py"), str(dmesg_path)],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise RuntimeError(f"mk_r9_tools failed: {r.returncode}")
    env = os.environ.copy()
    cache = CAP_SRC / "zigcache"
    for sub in ("local", "global", "tmp"):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    env["ZIG_LOCAL_CACHE_DIR"] = str(cache / "local")
    env["ZIG_GLOBAL_CACHE_DIR"] = str(cache / "global")
    env["TMP"] = str(cache / "tmp")
    env["TEMP"] = str(cache / "tmp")
    r = subprocess.run([py, str(CAP_SRC / "build_module.py"), *names],
                       capture_output=True, text=True, env=env)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise RuntimeError(f"build_module failed: {r.returncode}")
