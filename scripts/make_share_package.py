#!/usr/bin/env python3
"""Build the self-contained A7R3A C1 reference package for the other R3 developer."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(r"E:\Agent")
C1 = ROOT / "backbone_work" / "bird_eye_train_c1_20261230"
SHARE = ROOT / "A7R3A_C1_share_20261230"
ZIP_PATH = ROOT / "A7R3A_C1_share_20261230.zip"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def copy_file(rel: str, dest_rel: str | None = None) -> None:
    src = C1 / rel if not Path(rel).is_absolute() else Path(rel)
    dest = SHARE / (dest_rel or rel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copy2(src, dest)


def copy_py_dir(src_rel: str, dest_rel: str) -> None:
    src = C1 / src_rel
    dest = SHARE / dest_rel
    dest.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.py")):
        shutil.copy2(p, dest / p.name)


def copy_tree_ignore(src: Path, dest: Path, ignore_names=("__pycache__",)) -> None:
    def ignore(dirname, names):
        return [n for n in names if n in ignore_names or n.endswith(".pyc")]
    shutil.copytree(src, dest, ignore=ignore, dirs_exist_ok=True)


def main() -> int:
    if SHARE.exists():
        if SHARE.resolve() != Path(r"E:\Agent\A7R3A_C1_share_20261230").resolve():
            raise SystemExit(f"refusing to remove unexpected path: {SHARE}")
        shutil.rmtree(SHARE)
    SHARE.mkdir(parents=True)

    # Top-level docs
    copy_file("README_FOR_R3.md", "00_README_FOR_R3.md")
    copy_file(ROOT / "A7R3A-鸟眼候选C1-对照试验报告-20261230.md", "01_REPORT_CN.md")
    copy_file("HARDWARE_RUNBOOK.md", "02_HARDWARE_RUNBOOK.md")
    copy_file(ROOT / "A7R3A_C1-当前情况说明-20261230.md", "03_CURRENT_STATUS.md")

    # Scripts and camera helpers
    copy_py_dir("scripts", "scripts")
    copy_py_dir("camera", "camera")

    # Kernel-module sources: exclude boot-address-generated r9_rearm/r9_read files.
    (SHARE / "cap_src").mkdir(parents=True, exist_ok=True)
    for name in ("aed_sync9.c", "aed_sync9.ko", "meta_aed_sync9.S",
                 "build_module.py", "mk_r9_tools.py"):
        copy_file(f"cap_src/{name}", f"cap_src/{name}")
    (SHARE / "cap_src" / "README_CAP_SRC.md").write_text(
        "# cap_src 说明\n\n"
        "- `aed_sync9.c` / `aed_sync9.ko` / `meta_aed_sync9.S`：与启动地址无关的 hook 模块源码/构建产物。\n"
        "- `build_module.py`、`mk_r9_tools.py`：Zig 0.13 构建脚本与现场生成器。\n"
        "- **本包故意不包含** `r9_rearm.c/.ko`、`r9_read.c/.ko`：它们把某一次启动的 `aed_sync9` 静态地址烘焙进代码；"
        "每次相机启动/重新装 hook 后必须从当前 `busybox dmesg | busybox grep 'aed_sync9:'` 行重新运行 "
        "`mk_r9_tools.py <dmesg.txt>` 并编译，绝不能复用旧 boot 地址。\n"
        "- `aed_sync9` 安装后不可 rmmod；vtable hook 留在 RAM，相机重启后清除。\n",
        encoding="utf-8",
    )
    (SHARE / "cap_src" / "r9_sync_dmesg.EXAMPLE.txt").write_text(
        "[ 33.417350] aed_sync9: apply=0 arm_va=<ARM_VA> in_hits=<IN_HITS_VA> "
        "out_hits=<OUT_HITS_VA> ring_in=<RING_IN_VA> ring_out=<RING_OUT_VA> "
        "cap_info=<CAP_INFO_VA> cap_param=<CAP_PARAM_VA> cap_q=<CAP_Q_VA> "
        "frame=<FRAME_VA> frame_max=136320\n",
        encoding="utf-8",
    )

    # Candidate binaries and metadata (only C1, marker, C0)
    for name in sorted((C1 / "candidates").glob("bird_eye_stage74_c1_full_ep12*")):
        copy_file(name, f"candidates/{name.name}")
    for name in sorted((C1 / "candidates").glob("bird_eye_stage74_c1_marker*")):
        copy_file(name, f"candidates/{name.name}")
    for name in sorted((C1 / "candidates").glob("bird_eye_stage74_r4b_ep02*")):
        copy_file(name, f"candidates/{name.name}")

    # Candidate PC weight directories
    copy_tree_ignore(C1 / "work" / "bird_eye_stage74_c1_full_ep12_weights",
                     SHARE / "work" / "bird_eye_stage74_c1_full_ep12_weights")
    copy_tree_ignore(C1 / "work" / "bird_eye_stage74_c1_marker_weights",
                     SHARE / "work" / "bird_eye_stage74_c1_marker_weights")

    # Checkpoints and selected training run files
    copy_file("baseline_r4b_calib/params_ep02.pt", "baseline_r4b_calib/params_ep02.pt")
    copy_file("baseline_r4b_calib/metrics_ep02.json", "baseline_r4b_calib/metrics_ep02.json")
    for rel in ("params_ep12.pt", "train.log", "train_summary.json",
                "metrics_ep12.json", "metrics_epochs.json"):
        copy_file(f"runs/c1_full/{rel}", f"runs/c1_full/{rel}")

    # Dataset examples
    for name in ("same_domain_train.csv", "same_domain_val.csv",
                 "a7r3a_annotations_r4_clean.json", "split_crossday.json",
                 "same_domain_negatives_r4.json", "camera_aux_frames.json",
                 "a7r3a_annotations_manifest.csv"):
        copy_file(f"dataset/{name}", f"dataset_examples/{name}")

    # Reports (all files; hardware_images subdir comes along)
    copy_tree_ignore(C1 / "reports", SHARE / "reports")

    # Raw hardware captures: keep evidence files, drop large layer dumps/x64 duplicates.
    capture_dirs = ["r9_capture_factory", "r9_capture_c0", "r9_capture_marker",
                    "r9_capture_c1", "r9_capture_c1b", "r9_capture_c1_final"]
    keep = ["r9_meta.bin", "r9_frame.bin", "b0_Y.npy", "b0_Y.png",
            "roi_Y.npy", "roi_Y.png", "capture_parsed.json"]
    for d in capture_dirs:
        src = C1 / d
        dst = SHARE / "hardware_captures" / d
        dst.mkdir(parents=True, exist_ok=True)
        for f in keep:
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
    # One representative layer dump from C1 first capture (N0..N6 details)
    ex = C1 / "r9_capture_c1" / "layers_C1_full_ep12_c1.npz"
    if ex.exists():
        (SHARE / "hardware_captures" / "example_layers").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ex, SHARE / "hardware_captures" / "example_layers" / ex.name)

    # Hardware images top-level convenience copy + camera logs
    copy_tree_ignore(C1 / "reports" / "hardware_images", SHARE / "hardware_images")
    (SHARE / "camera_logs").mkdir(parents=True, exist_ok=True)
    for p in sorted((C1 / "camera").glob("*.log")):
        shutil.copy2(p, SHARE / "camera_logs" / p.name)

    # SHA-256 manifest
    lines = []
    for p in sorted(x for x in SHARE.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt"):
        rel = p.relative_to(SHARE).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    (SHARE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Package metadata inside the share (zip hash is written to the external sidecar after zipping)
    total_files = sum(1 for p in SHARE.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in SHARE.rglob("*") if p.is_file())
    payload = {
        "status": "OK",
        "share_dir": str(SHARE),
        "zip": str(ZIP_PATH),
        "zip_hash_note": "final zip hash is in the sibling .zip.sha256 file",
        "file_count": total_files,
        "unzipped_bytes": total_bytes,
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "excluded": ["1.4GB caches", "generated boot-address r9_rearm/r9_read modules",
                     "other R4 intermediate candidates/checkpoints", "all raw training images"],
    }
    (SHARE / "PACKAGE_INFO.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # rebuild checksums including PACKAGE_INFO
    lines = []
    for p in sorted(x for x in SHARE.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt"):
        rel = p.relative_to(SHARE).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    (SHARE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    shutil.make_archive(str(ZIP_PATH.with_suffix("")), "zip", root_dir=SHARE.parent, base_dir=SHARE.name)
    payload["zip_size"] = ZIP_PATH.stat().st_size
    payload["zip_sha256"] = sha256_file(ZIP_PATH)
    ZIP_PATH.with_suffix(".zip.sha256").write_text(
        f"{payload['zip_sha256']}  {ZIP_PATH.name}\n", encoding="utf-8")
    (ROOT / "A7R3A_C1_share_20261230.PACKAGE.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
