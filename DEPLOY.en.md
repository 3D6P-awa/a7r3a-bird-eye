# A7R3A Bird-Eye C1 Deployment & Test Guide (RAM-only, no Flash)

**English** | [中文](DEPLOY.md)

> Applies to **Sony A7R3A (ILCE-7RM3A), firmware 1.00**  
> Purpose: make the C1 candidate in this repository take effect temporarily in **camera RAM** (bind-overlay `/usr/sabin/sa_aed.bin`), and use `aed_sync9` to capture same-job data for verification.  
> **Nothing is written to Flash.** A camera restart or power loss restores the factory state.  
> C1 is a research candidate (64×64 windows near threshold, wing false positives, OOB/text false locks, ROI coverage and burst dropout remain). **It is not a finished deliverable.**

> **A7R3 (ILCE-7RM3) note:** R3 has the same `sa_aed.bin`, so the C1 weights and model-level parts apply as well — and **R3 has already been tested successfully (community report)**. However, the `av-cam` addresses, thresholds, hooks, `camera/` scripts and deployment flow in this guide are written for A7R3A fw 1.00; on R3, use the corresponding R3 tools/flow. See [Qiliyan-Apocalypse/a7r3-bird-eye](https://github.com/Qiliyan-Apocalypse/a7r3-bird-eye).

---

## 0. Read first: safety rules

1. **Never run any Flash erase/write, firmware upgrade, firmware write or partition-modification command.** This procedure only uses `/tmp_bt` (tmpfs) + `mount -o bind`; modules live only in RAM.
2. **Never reuse `r9_read` / `r9_rearm` modules built for an old boot address.** They embed the static `aed_sync9` addresses of one boot. After every boot/hook install, regenerate them from the current dmesg line and recompile (`c1_cam_arm.py` / `c1_cam_read.py` call `mk_r9_tools.py` + `build_module.py` automatically). Old-address modules have caused kernel crashes and camera restarts.
3. **`aed_sync9` cannot be removed with `rmmod`** (the vtable hook stays in RAM). To finish or recover, **power off / remove the battery** once; the camera returns to factory state.
4. **Do not install `aed_sync9` while `aed_sync8` is still in RAM** (the vtable check rejects it); restart the camera first.
5. **marker is only for verifying "weights were actually loaded"** (score constantly ≈0.99966). Never use it as a product or for long-term use.
6. Do not use unknown/old-address modules while the camera is on. If the kernel crashes or the camera restarts, this is a RAM-hook/wrong-module issue — power-cycle to return to factory state (nothing was written to Flash).
7. Use a charged battery, a direct USB cable (no hub), and set USB connection to **Mass Storage**.

> This repository **does not include**: Sony firmware/update packages, the factory `sa_aed.bin`, the `deploy_ram` service-mode tool and USB driver stack (they live in the `A7R3A-expanded-menu-1.32` project), the Zig toolchain itself, or training images.  
> You must provide these local dependencies yourself (see §1).

---

## 1. Prerequisites (one-time setup)

### 1.1 Files and directories

Clone/extract this repository to any writable directory; `$r` below means the repo root. The scripts resolve paths as "repo root = C1 working directory" (parent of `camera/`). `candidates/`, `scripts/`, `cap_src/`, `baseline_r4b_calib/`, and `work/` live under the repo root and are used directly.

> Only need the model bin? Download `bird_eye_stage74_c1_full_ep12.bin` from the [v0.1-c1 Release](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.1-c1) and place it at `candidates\bird_eye_stage74_c1_full_ep12.bin` in the repository. The deployment scripts, hook and verification tools are still in this repository; the Release just saves you from searching the tree.

External dependency paths default to the original workspace `E:\Agent` and can be overridden with environment variables (set in the same PowerShell session):

| Variable | Meaning | Default |
|---|---|---|
| `A7R3A_MENU_PROJ` | A7R3A expanded-menu project directory (provides `deploy_ram.py`, `.toolchain`, and the USB/service-mode stack under `host/vendor`) | `E:\Agent\a7r3a-research\menu-migration\vendor\src-v1.32\A7R3A-expanded-menu-1.32` |
| `A7R3A_ROOT` | Base directory for the defaults above | `E:\Agent` |
| `A7R3A_ZIG` | Zig 0.13 executable | `E:\Agent\a7r3a-research\tools\zig-windows-x86_64-0.13.0\zig.exe` |
| `A7R3A_PYLIB` | Directory containing `pyelftools` (optional; only for post-build ELF summaries) | `E:\Agent\wb-research\pylibs` |
| `A7R3A_FACTORY_WEIGHTS` | Factory weight directory (PC comparison only; if missing, factory and C0 comparisons are skipped) | `E:\Agent\另一位R3开发者A协助\文件2\sa_aed_weights` |
| `A7R3A_FACTORY_BIN` | Your own extracted factory `sa_aed.bin` (reference/verification only; not distributed here) | `E:\Agent\a7r3a-research\n15_extracted\sabin\sa_aed.bin` |

Example (if not in default locations):

```powershell
$env:A7R3A_MENU_PROJ = 'D:\a7r3a\A7R3A-expanded-menu-1.32'
$env:A7R3A_ZIG       = 'D:\tools\zig-windows-x86_64-0.13.0\zig.exe'
$env:A7R3A_FACTORY_WEIGHTS = 'D:\a7r3a\sa_aed_weights'   # optional
```

### 1.2 Python environment

A Python with **numpy / torch / Pillow** is required (the original workspace uses `E:\Agent\af-train-env\Scripts\python.exe`; CPU torch works for PC comparison, just slower).

```powershell
$py = 'E:\Agent\af-train-env\Scripts\python.exe'
$r  = '<repository root>'
& $py -c "import numpy, torch, PIL; print('OK', torch.__version__)"
```

- `camera/` scripts import `deploy_ram` (from `A7R3A_MENU_PROJ`'s `host/` and `vendor/`); this controls whether the script can enter the service terminal and upload/read files. If it fails with `ModuleNotFoundError: deploy_ram`, set `A7R3A_MENU_PROJ` or install the project.
- `c1_cam_arm.py` / `c1_cam_read.py` call `cap_src/mk_r9_tools.py` + `cap_src/build_module.py` to build ARM modules on the spot. `A7R3A_ZIG` must point to Zig 0.13 (the scripts redirect Zig caches to `cap_src/zigcache/`; make sure it is writable; no admin rights needed).

### 1.3 Camera state

- A7R3A firmware 1.00, boots normally, direct USB cable, USB connection set to **Mass Storage**.
- Confirm the factory `sa_aed.bin` on the camera (MD5 `4c22de8c53b0a77f63e843bd7675f401`). If a previous test left RAM overlays/hooks, **restart the camera first** (RAM bind mounts and hooks are cleared).
- Menu: enable **Animal Eye AF** (AF-S / AF-C / drive burst can all be used for testing).
- Prepare a target: a real bird, or a **full-screen bird image** on a monitor/tablet (avoid browser cursors and window borders; use the same image for best A/B comparison).

---

## 2. Flow overview

```
(optional) factory baseline -> setup --candidate c1 -> arm -> unplug USB / point at bird, half-press AF, wait a few seconds / replug
-> read --tag c1 -> (switch candidate: repeat setup/arm/read) -> unmount -> verify FACTORY_MD5_OK -> power-cycle to clear the hook
```

Time reference: `setup` takes tens of seconds; `arm` compiles two small modules; camera capture takes a few seconds; `read` pulls a few MB of data plus PC comparison (fast with a GPU, slower on CPU).

---

## 3. Steps

> Run the commands below in PowerShell; `$py` and `$r` are defined in §1. The original scripts in `E:\Agent\backbone_work\bird_eye_train_c1_20261230` use the same flow, but the freshly cloned repo is already path-adapted.

### 3.1 (Optional) Factory baseline: no mount, hook only

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate factory
```

`factory` only unmounts any existing bind/tmpfs and installs `aed_sync9.ko` (no candidate mounted), then checks the factory MD5. Wait for `SETUP_OK factory`.

Then, only if you need the factory angle baseline:

```powershell
& $py "$r\camera\c1_cam_arm.py"
# after ARMED_OK: unplug USB -> point at a bird/text, wait a few seconds -> replug USB
& $py "$r\camera\c1_cam_read.py" --tag factory --outdir "$r\r9_capture_factory" --no-compare
```

Factory angles should be non-zero (historically −10.06° / −5.48° / −24.04°). If you do not need the baseline, skip to 3.2.

### 3.2 Mount C1 + install the hook

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate c1
```

The script will:

1. Read `/proc/modules`: if `aed_sync8` is loaded, it aborts (**restart the camera**); if `aed_sync9` is already loaded, it skips insmod (hook kept).
2. Read `candidates/bird_eye_stage74_c1_full_ep12.bin` and check size 1,080,708 B and MD5 `b2d8b610d93e7c69cfa83e1bd9406e3f`.
3. Mount `/tmp_bt` tmpfs (16 MB), upload the candidate to `/tmp_bt/sa_aed.bin`, verify MD5, `chmod 644`, `chown 57285:1000`, `touch -t 202103230000`.
4. `mount -o bind /tmp_bt/sa_aed.bin /usr/sabin/sa_aed.bin`, then print the mounted file MD5 (should equal the candidate MD5).
5. Upload and `insmod /tmp_bt/aed_sync9.ko`; dmesg should show `aed_sync9: apply=0 ...` with an address line (`arm_va=... in_hits=... ring_in=... cap_param=... frame=... frame_max=...`), saved to `r9_sync_dmesg.txt`.

**Success indicators**: the script ends with `SETUP_OK c1 ...`, `/proc/modules` lists `aed_sync9`, and the mounted MD5 equals the candidate MD5.

> If `aed_sync9 did not apply` / `apply != 0`: stop; power-cycle and retry, or inspect the hook installation environment.  
> If `candidate c1 bad size/md5`: the file was modified/corrupted; re-download from the repo; do not edit the hashes in `cam_common.py` to bypass the check.

### 3.3 arm (generate rearm/read modules for this boot, exit terminal)

```powershell
& $py "$r\camera\c1_cam_arm.py"
```

The script will:

1. Confirm `aed_sync9` is loaded (if the camera rebooted: `aed_sync9 is not loaded; camera rebooted? rerun c1_cam_setup.py`).
2. Parse this boot's addresses from `r9_sync_dmesg.txt` (or the current dmesg's `aed_sync9:` line), call `mk_r9_tools.py` to generate `r9_rearm.c` / `r9_read.c` / `meta_r9_*.S`, and compile with Zig.
3. Upload and `insmod /tmp_bt/r9_rearm.ko`. **Note: `r9_rearm`'s `init_module()` writes arm/cap_info and returns −1 by design, so insmod reporting an error is expected**; check dmesg for `r9_rearm: arm=1 cap=0`.
4. Disable the service terminal (`terminal disabled`) and print `ARMED_OK`.

**Success indicators**: `ARMED_OK` and `terminal disabled`. The camera returns to normal live view.

### 3.4 Trigger AF on the camera (key step)

1. **Unplug USB** (as prompted after ARMED_OK).
2. Point the camera at a real bird, or at a **full-screen bird image** on a monitor/tablet (no browser arrow/window border; use the same image for A/B).
3. Ensure **Animal Eye AF** is enabled; half-press AF (AF-S, AF-C or drive burst are all valid tests).
4. **Hold for a few seconds** (`aed_sync9` rings continuously record IN/OUT; the one-shot capture completes after arming when the first `OUT q[11] == IN p[13]` job appears).
5. **Replug USB** to the computer.

> If the first attempt does not complete (`status != OK` / `same_job_tag_match=false`), run `c1_cam_arm.py` again (re-arm), then repeat unplug/plug + focus. Usually one retry is enough.

### 3.5 Read back and parse (and PC comparison)

```powershell
& $py "$r\camera\c1_cam_read.py" --tag c1 --outdir "$r\r9_capture_c1"
```

The script will:

1. Rebuild and compile `r9_read.ko` from the saved dmesg addresses; upload and insmod.
2. Read `aed_sync9` metadata (1314 words) and the full b0 frame (up to 136,320 B, in five 32 KiB chunks) via `/dev/mem`; save `r9_meta.bin` and `r9_frame.bin`.
3. Run `scripts/r9_parse_capture.py` to write `capture_parsed.json`, `b0_Y.npy/png`, `roi_Y.npy/png` (if present).
4. If `status == OK` and `--no-compare` was not passed, run `scripts/c1_compare_capture.py`: rebuild the 64×64 input on PC from the same b0 frame/ROI, run the C0 checkpoint / C1 weights / marker weights (plus factory if `A7R3A_FACTORY_WEIGHTS` is set), and write `capture_compare_<tag>.json`, `layers_<model>_<tag>.npz`, `x64_<tag>.npy`.
   - Without `A7R3A_FACTORY_WEIGHTS`, factory and C0 checkpoint comparisons are skipped automatically (C0 needs the factory base weights to build the model; C1 and marker weight directories do not).
   - To skip PC comparison entirely (e.g. no torch / data-only): add `--no-compare`.

**Success indicators**:

- Console prints the parse result; `capture_parsed.json` contains:
  - `"status": "OK"`;
  - `cap_info.state == 2`, `cap_info.same_job_tag_match == true`, `in_tag == out_tag`;
  - `param.roi` (cx,cy,rw,rh,top_left_x/y), `param.b0` (w,h,stride);
  - `q.score`, `q.score_q16`, `q.points_px`, `q.angles_deg`, `q.tag`, `q.valid`.
- If PC comparison ran: `capture_compare_c1.json` has per-model `score_pc`, `score_device`, `score_diff_pc_minus_device`, `point_compare[*].dist_px`.
- Known phenomenon (not necessarily a fault): a low device `q.score` may simply mean this job's ROI did not cover the eye center (C1 ROI coverage issue). **Do not use it alone to judge weight loading**; use the marker test (§3.7).

### 3.6 Switch candidates / repeat tests

- Switch candidates within one boot: run `c1_cam_setup.py --candidate c0|marker|c1` again (re-binds, reuses the hook, does not insmod again).
- `arm` is a one-shot latch: run `c1_cam_arm.py` again before each new capture (`r9_rearm` sets arm=1 and clears cap_info).
- After switching candidates, repeat unplug/plug + bird focus, then `read`.
- C0/marker hashes are hard-coded in `cam_common.py`; do not substitute modified bins (validation will fail).

### 3.7 marker load verification (recommended when weight loading is in doubt)

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate marker
& $py "$r\camera\c1_cam_arm.py"
# ARMED_OK -> unplug -> half-press AF on the same bird image for a few seconds -> replug
& $py "$r\camera\c1_cam_read.py" --tag marker --outdir "$r\r9_capture_marker"
```

**Interpretation**:

- Device `q.score` ≈ **0.99966** (Q16 ≈ 65514) with repeated high OUT ring values → marker was loaded and the mount/load path works;
- If marker still gives low scores (0.003–0.03), it was not actually loaded / a shared-memory old object was reused; check `reports/` history and toggle Animal Eye AF off→on then retry.

### 3.8 Finish: unmount + verify factory + power-cycle

```powershell
& $py "$r\camera\c1_cam_unmount.py"
```

The script unmounts `/usr/sabin/sa_aed.bin` and `/tmp_bt`, checks `/proc/mounts` for `sa_aed`, and verifies the `/usr/sabin/sa_aed.bin` MD5.

**You must see `FACTORY_MD5_OK`** (factory MD5 `4c22de8c53b0a77f63e843bd7675f401`).

Then **power off / remove the battery and restart** to clear the `aed_sync9` hook in RAM (a reboot clears RAM mounts and modules, returning to factory state). If you only unmount while the camera stays on, the hook remains; restart before the next test (the script will also skip insmod if `aed_sync9 already loaded`, but final cleanup still requires a restart).

> If `FACTORY_MD5_BAD`: stop; do not write anything. Check whether the mount is busy and failed to unmount; power-cycle and recheck the factory MD5 (Flash was not modified; a reboot should restore factory state).

---

## 4. What success looks like (2026-12-30 hardware record)

| Capture | Device score | PC comparison / diff | P1/P2/P3 point diffs | Ring | Notes |
|---|---:|---|---|---|---|
| factory (no mount) | 0.0 | — | — | max 0 / 0 ≥ Tlow | angles **−10.06°, −5.48°, −24.04°** (non-zero) |
| C0 r4b_ep02 | 0.000412 | PC 0.000428 (+1.57e-5) | 0.61 / 0.34 / 0.06 px | max 0.7643 / 1 ≥ Tlow | C0 weights are running; best point is off-frame |
| marker | **0.9996643** (Q16 65514) | PC 0.9996645 (+2.4e-7) | vs PC C1: 0.45 / 1.83 / 0.15 px | **32/32 high** | **load confirmed** |
| C1 round 1, 320×213 | 0.0000610 | PC 0.0000600 (−1.0e-6) | 0.55 / 0.53 / 0.14 px | max 0.4509 / 0 ≥ Tlow | latest 32 ROIs did not cover the eye center |
| C1 round 2, 160×106 | 0.0000763 | PC 0.0000816 (+5.3e-6) | 0.39 / 0.50 / 0.06 px | max 0.0107 / 0 ≥ Tlow | b0 dropped to 160×106 |
| C1 final reload, 320×213 | 0.0 | PC 0.0 (0) | 2.27 / 2.47 / 0.0 px | max 0.8058 / 2 ≥ Tlow, 1 ≥ Thigh | wing false positive and OOB high score |

Same-frame PC scan (C1 round 1, 320×213, eye around 197,86.5): C1 global max 0.999327 (1.67 px from eye), 65 eye-containing windows ≥ Tlow; C0 best point 71.47 px from eye, 0 eye-containing windows ≥ Tlow. See `reports/hardware_results_summary.json`, `01_REPORT_CN.md`, `03_CURRENT_STATUS.md`.

---

## 5. Troubleshooting

| Symptom | Action |
|---|---|
| `ModuleNotFoundError: deploy_ram` / no USB driver | `A7R3A_MENU_PROJ` points to the wrong project or the expanded-menu project is missing; set the variable. This repository does not include that project. |
| Cannot connect / enter service terminal | Confirm A7R3A FW1.00, direct USB cable, Mass Storage; close programs using the camera; use your previously verified `deploy_ram` service-terminal flow. |
| `aed_sync8 is already loaded` | Power-cycle the camera to clear the old hook; do not force-install sync9. |
| `aed_sync9 did not apply` / `apply=-...` | Hook installation failed; inspect the printed dmesg; power-cycle and retry. Do not run arm/read. |
| `aed_sync9 is not loaded; camera rebooted?` | A reboot clears RAM; rerun `c1_cam_setup.py --candidate c1`, then `c1_cam_arm.py`. |
| `aed_sync9 address line not found in ...r9_sync_dmesg.txt` | The dmesg file is stale/empty. Rerun `c1_cam_setup.py` (it does `dmesg -c`, insmods, and writes a fresh line); never hand-edit the address line. |
| `build_module failed` / Zig not found | Set `A7R3A_ZIG` to Zig 0.13; make `cap_src/zigcache/` writable. Missing `pyelftools` only skips summary printing, not the `.ko` build. |
| `insmod r9_rearm` reports an error/non-zero | **By design** (the module returns −1 after writing). Check dmesg for `r9_rearm: arm=1 ...` and confirm `ARMED_OK`. |
| `insmod r9_read` fails / `r9_read dmesg chunks missing` | Re-run arm then read; confirm the camera did not reboot and `aed_sync9` is still in `/proc/modules`; make sure nothing cleared dmesg. |
| `capture_parsed.json` has `status != OK` / `same_job_tag_match=false` | The first job after arming did not yield a matching tag. Re-run `c1_cam_arm.py`, unplug → point at bird → wait → replug; retry once. |
| `q.score` very low (e.g. 0.000x / 0.010x) | Check whether `param.roi` covers the eye center (compare `b0_Y.png`); C1 ROI coverage is a known issue; low score is not proof of failed loading. Use marker to confirm loading and PC comparison for the same ROI. |
| marker test also low | Check marker was really mounted (setup output/mounted MD5, `--candidate marker`), the camera was not rebooted before the test, and the hook is present; toggle Animal Eye AF off→on then arm/test again. |
| PC comparison fails (torch / missing weights) | Add `--no-compare` to collect data only, or use a Python with torch; the scripts skip factory/C0 automatically if `A7R3A_FACTORY_WEIGHTS` is absent (optional). |
| `c1_cam_unmount.py` prints `FACTORY_MD5_BAD` | Check `/proc/mounts` for `sa_aed`; if umount is busy, power-cycle and recheck MD5. **Do not write Flash or reflash.** |
| Camera abnormally behaves / kernel crash / auto reboot | Power off/remove battery, wait a few seconds, boot again; RAM mounts and hooks are cleared and factory state returns. Check for old-address modules/old dmesg; the scripts rebuild `r9_read/r9_rearm` every time. |
| Freeze/black screen after loading modules | Power-cycle (nothing was written to Flash). Do not load multiple hooks (sync8 + sync9). |

---

## 6. Output files

After one `read`, the `--outdir` (default `r9_capture/`) normally contains:

| File | Content |
|---|---|
| `r9_meta.bin` | 1314-word metadata (cap_info, 14-word AedInputParam, OUT q[0..11], ring_in 32×20, ring_out 32×20) |
| `r9_frame.bin` | Same-job b0 full frame (actual stride×h; up to 136,320 B) |
| `capture_parsed.json` | Parsed `status`, `cap_info`, `param` (b0/b1/b2/ROI/exec_id), `q` (score/score_q16/points_px/angles/tag), `ring_in`, `ring_out` |
| `b0_Y.png` / `roi_Y.png` | Y images of the full b0 frame and ROI (for visual eye/ROI checks) |
| `x64_<tag>.npy` | 64×64 input generated with the hardware corner-bilinear convention |
| `capture_compare_<tag>.json` | PC models (C0/C1/marker[/factory]) score, coordinates and point distance to device output for the same input |
| `layers_<model>_<tag>.npz` | C0/C1 intermediate tensors (N0–N6, f42/f60, feat_pre/se, hidden100, acc29/score) |
| `read_dmesg.txt` | dmesg of this read module (PA/lengths, etc.) |

Historical capture directory names: `hardware_captures/r9_capture_factory/`, `r9_capture_c0/`, `r9_capture_marker/`, `r9_capture_c1/`, `r9_capture_c1b/`, `r9_capture_c1_final/`.

---

## 7. References

- `01_REPORT_CN.md`: C1 control-experiment main report (A/B/C design and layer-by-layer parity; Chinese).
- `02_HARDWARE_RUNBOOK.md`: 2026-12-30 hardware runbook (earlier version of this guide; operations are equivalent; this guide adds path adaptation, env vars and troubleshooting).
- `03_CURRENT_STATUS.md`: PC/hardware results, current issues, C2 plan.
- `reports/hardware_results_summary.json`, `hardware_images/`, `camera_logs/`: raw records and screenshots.
- `docs/已知问题与下一步.md`: C1 issues, burst hypothesis and verification plan (Chinese).

> Again: **bind in RAM only, never write Flash; finish with `c1_cam_unmount.py` showing `FACTORY_MD5_OK`, then power-cycle to clear the hook.**
