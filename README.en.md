# Peregrine AF · 游隼 | Bird-Eye Autofocus for Sony A7R3A

**English** | [中文](README.md)

## Peregrine model versions

| Version | Original name | Status |
|---|---|---|
| [Peregrine P1](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.1-c1) | `C1 full ep12` | Baseline with model loading and coordinate output verified on the A7R3A |
| [Peregrine P2](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.2-c2-offset) | `C2_offset` | Experimental prerelease for off-center crops. Camera AF gains remain unconfirmed. |
| [Peregrine P3](docs/Peregrine_P3.md) | `deep17_c1_budget` | Full-frame search candidate with independent offline evaluation complete; not tested on camera |

P1 and P2 retain their original release tags, filenames and SHA-256 checksums. Earlier reports refer to them as C1 and C2_offset respectively. P3 identifies the model generation. Training rounds are tracked separately.

**Peregrine P3 offline evaluation:** the main candidate hit 5,974/7,781 bird images (76.78%) at the fixed test threshold, with background triggers on 327/6,644 images (4.92%). C2 scored 47.18% and C1 scored 37.37% on the same offline test. P3 has not been tested on an A7R3A, and this repository does not yet host a downloadable P3 model. See the [P3 model card and acceptance limits](docs/Peregrine_P3.md).

**[Peregrine P2 (C2_offset) pre-release](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.2-c2-offset)** · [Download BIN](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset.bin) · [Model card and results](docs/C2_offset.md)

Offline hit rate on annotated eye crops rose from 50.70% to 57.38%. The first camera trial showed no clear improvement. AF weight consumption remains unverified. C1 remains the baseline.

**Download Peregrine P1 (C1)** [v0.1-c1 Release](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.1-c1) — direct [`bird_eye_stage74_c1_full_ep12.bin`](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.1-c1/bird_eye_stage74_c1_full_ep12.bin) (1,080,708 B; SHA-256 `124E5DCA…566D`). The release also carries the complete int16 weights NPZ, manifest, CLI verify JSON and writable-keys list.

**Summary** — Retraining and hardware verification of the A7R3A bird-eye autofocus model (SA-AED Stage74). C1 (full ep12) is a 1,080,708-byte `sa_aed.bin` candidate whose training/device coordinate convention has been fixed and verified on a real A7R3A (marker load confirmation, PC–device score/point parity). Same-domain holdout: mean 3.04 grid px, hit@3 65.4%, hit@5 84.6% (CUB val 2.89 px). Deployment is RAM-only (tmpfs + bind mount), never flash. It is a research candidate, not a finished product: 64×64 eye windows score low, wing/OOB/text false positives and ROI-coverage / burst-tracking drift remain. Start with [DEPLOY.en.md](DEPLOY.en.md) and the Chinese notes [docs/已知问题与下一步.md](docs/已知问题与下一步.md). License: non-commercial research only — no commercial use, resale or paid redistribution.

![C1 bird-eye scan overlay](hardware_images/c1_frame_scan_overlay.png)

> Sony A7R3A (ILCE-7RM3A, firmware 1.00): bird-eye recognition by retraining the camera's original SA-AED animal-eye AF pipeline, exporting weights, and **RAM-only hardware deployment**.
>
> **Status: C1 (coordinate-fixed candidate) has been confirmed on real hardware** for weight loading, the corrected coordinate convention, and same-job PC/device parity — but it is **not a finished product**. Known issues: 64×64 eye windows sit near Tlow; wing/body false positives; OOB-edge and text/hat false locks; limited ROI coverage in camera rings; focus box leaves the bird eye during burst shooting while moving the camera.
>
> **Safety warning**: every experiment uses only `/tmp_bt` tmpfs + `mount -o bind` to overlay `/usr/sabin/sa_aed.bin` in RAM, and **never writes Flash**. A camera restart restores the factory state. `aed_sync9.ko` **cannot be removed with rmmod** (power-cycle to clear it); modules compiled for an old boot address (`r9_read`/`r9_rearm`) have caused kernel crashes and camera restarts. **Do not try this on a camera unless you understand the procedure.**
>
> **Copyright & license**: original content © 2026 3D6P-awa (A7R3A Research Contributors), under the **A7R3A Research Non-Commercial License v1.0** (see [LICENSE](LICENSE)): personal study, non-commercial research and non-profit teaching only; **commercial use, resale, paid redistribution, paywalled/members-only distribution and bundled sales are prohibited without written permission** (contact @3D6P-awa on GitHub). See [DISCLAIMER.md](DISCLAIMER.md) for third-party and Sony rights.

## A7R3 / ILCE-7RM3 compatibility

- R3 v3.10 and A7R3A have **byte-identical `sa_aed.bin`** (1,080,708 B, SHA-256 `a3e0d18d…e93d`): the SA-AED structure, Stage74 fixed-point model, weight layout, 44B output mapping, model-level analysis **and the C1 weights** in this repository are applicable to R3; **R3 has already been tested successfully (community report)**.
- The **camera-side scripts** (`av-cam` addresses, thresholds, ROI scheduling, `aed_sync9/r9`, `camera/` deployment flow) are written for **A7R3A fw 1.00**. R3 has a different `av-cam.bin`; on R3, use the corresponding R3 tools/flow and check the R3-specific thresholds and ROI.
- R3-specific offline evaluation, V9-R2 Eye, on-camera eye-box and burst analysis are in the community repository [Qiliyan-Apocalypse/a7r3-bird-eye](https://github.com/Qiliyan-Apocalypse/a7r3-bird-eye).

---

## 1. One-minute summary

- **The coordinate-convention bug is confirmed and fixed**: the old training target `raw=(u−0.5)×16384` (window center=0) and the device decoding `raw=u×16384` (window center=8192) differ by +8192 raw.
  - Same-domain holdout (18 images / 26 eye points) under the device formula: C0 **44.260 grid px / hit@3 0% / hit@5 0%**; C1 **3.044 grid px / hit@3 65.4% / hit@5 84.6%** (CUB val 2.887, CAM-aligned 3.369).
- **Weight loading is confirmed**: marker weights produced 32/32 OUT scores ≈ **0.9996643** on hardware; factory weights give non-zero angles (−10.06° / −5.48° / −24.04°), while C0/C1/marker candidates give 0°.
- **Same-job parity is confirmed**: `aed_sync9` captures the full b0 frame, the 14-word AedInputParam, and OUT q[0..11] from the same job (`OUT q[11] == IN p[13]`). PC predictions for C0/C1 differ from device output points by ≤ 0.75 px and score by about 1e-5.
- **C1 really does find bird eyes on real frames**: on a live b0 frame the best eye-containing window scored **0.999327** at **1.67 px** from the eye (C0's best eye-containing window: 0.000404; its best-scoring point was 71 px away); 65 eye-containing windows were ≥ Tlow.
- **C1 still has clear defects** (details in §5 and `docs/已知问题与下一步.md`):
  - 64×64 eye windows score only 0.475–0.490, **below Tlow 0.4928**; 80–120 windows give 0.853–0.9999;
  - wing/body false positive **0.805786** (above Thigh 0.8); out-of-bounds edge **0.679703** (above Tlow); users also observed locks on text/hat edges;
  - in the first C1 hardware ring, **none of the latest 32 jobs' ROIs covered the eye center**, while a PC scan of the same frame found 65 eye-containing windows ≥ Tlow;
  - during drive-mode burst shooting (Hi+/Hi/Mid/Lo) while moving the camera, the focus box leaves the bird eye (field observation; mechanism still to be measured with `aed_sync9` rings — see `docs/已知问题与下一步.md`).
- **P2 training plan recorded at P1** — continue from the C1 checkpoint, **do not change the coordinate convention**; add hard negatives, 64×64 eccentric positives, and work on ROI coverage / single-dual-head / threshold calibration. Do not use marker as a product and do not solve false positives by merely lowering thresholds.

---

## 2. Versions and hashes

| Version | Role | File | MD5 | SHA-256 |
|---|---|---|---|---|
| **C1 full ep12** | **Current last version / coordinate-fix verification candidate / C2 starting point** | `candidates/bird_eye_stage74_c1_full_ep12.bin` | `b2d8b610d93e7c69cfa83e1bd9406e3f` | `124E5DCA0B7692377CBB5BAD348C71D4BD67C1B7D36D2BC99394CF8DAF9E566D` |
| marker | **Load-verification only** (score constantly ≈0.9996645); never a product | `candidates/bird_eye_stage74_c1_marker.bin` | `6be9a172339c4bd60655d69de8a5d4fa` | `FFA647F5B19CCEF2DF93F8EE2C00E9F19D61CDD2E8AABD3ABDA2924B710BAFEF` |
| C0 r4b_ep02 | Control baseline (old center=0 convention) | `candidates/bird_eye_stage74_r4b_ep02.bin` | `7e2d75179a3c100561ecf0922709a87a` | `E4238B72FE8601C7A68BD692FBF997801ECB00017DC3991F08B416A2DDE4F1C1` |
| factory | Rollback baseline (**not distributed in this repository**) | camera `/usr/sabin/sa_aed.bin` | `4c22de8c53b0a77f63e843bd7675f401` | `a3e0d18dea450b1faf49ace7cba0ba1eb1cd3f118b88d21e076438b584a2e93d` |

- All candidates are **1,080,708 B**. C1 contains 78 writable records; CLI verify reports `ok=true`, 0 changes outside the writable region, padding OK, 0 int16 overflows.
- **C2 starting checkpoint**: `runs/c1_full/params_ep12.pt` (continue from it, not from the factory baseline).
- Historical candidates (archive only; **R1–R3 failed on hardware — do not deploy**): `history/candidates/bird_eye_stage74_r{1,2,3}.bin`; MD5 values `9edb7ce8d88c1ec2f86ee82dc780e7e8`, `12e7f0e77f5c6b0db1100d28e9cb171f`, `534750d3fa2269676130e0455adeb88f`.
- Checksums: `SHA256SUMS.txt`, `PACKAGE_INFO.json`; each candidate directory also includes a manifest, CLI verify JSON, int16 NPZ and writable-keys list (`candidates/`).

---

## 3. Repository layout

```
README.md                     Chinese README (with English summary)
README.en.md                  This file
DEPLOY.md                     Chinese deployment/test guide (RAM-only)
DEPLOY.en.md                  English deployment/test guide
00_README_FOR_R3.md           Entry note for the R3 developer
01_REPORT_CN.md               C1 control-experiment report (Chinese)
02_HARDWARE_RUNBOOK.md        Hardware runbook executed on 2026-12-30
03_CURRENT_STATUS.md          Current status: metrics, hardware results, issues, C2 plan
DISCLAIMER.md                 Disclaimer and safety boundaries
candidates/                   C1/C0/marker candidate bins, manifests, int16 weights, writable keys
camera/                       c1_cam_setup.py / c1_cam_arm.py / c1_cam_read.py /
                              c1_cam_unmount.py / cam_common.py
cap_src/                      aed_sync9 source and .ko, mk_r9_tools.py (per-boot dmesg generator),
                              build_module.py, README_CAP_SRC.md
scripts/                      34 scripts: Stage74 forward, training/export, r9 parsing, PC compare,
                              live-frame scan, self-tests, etc.
dataset_examples/             annotation lists, same-domain train/val CSVs, splits, negatives (indexes)
baseline_r4b_calib/           C0 checkpoint (params_ep02.pt + metrics JSON)
runs/c1_full/                 C1 training outputs: params_ep12.pt, metrics, train.log, train_summary
reports/                      54 reports/metrics (hardware_results_summary.json, scans, etc.)
hardware_captures/            Raw hardware captures: factory/C0/marker/C1/C1b/C1_final + example_layers
hardware_images/              Hardware overlays and b0 images
camera_logs/                  23 setup/arm/read/unmount logs
work/                         C1/marker trained weight directories (manifest + nested weight files)
history/                      R1–R4 hardware records, R4 corrections, weight-address overview,
                              task books and historical candidate bins (r1/r2/r3)
docs/已知问题与下一步.md       Known issues (incl. burst hypothesis) and C2 plan
SHA256SUMS.txt                Package checksums
```

> `cap_src/` deliberately does **not** include source or `.ko` for `r9_rearm`/`r9_read`: they bake one boot's static `aed_sync9` addresses into the code. After every boot / hook install they must be regenerated from the current `busybox dmesg | busybox grep 'aed_sync9:'` line and recompiled (see DEPLOY §5).
>
> This repository does not contain the factory `sa_aed.bin`, Sony firmware/update packages, raw training images, large training caches, the extended-menu project, or the Zig toolchain itself.

---

## 4. Deployment at a glance

> Full step-by-step instructions, prerequisites, troubleshooting and cleanup are in **[DEPLOY.en.md](DEPLOY.en.md)**. The scripts resolve the repo root as the C1 working directory (parent of `camera/`); external dependencies can be overridden with environment variables.

```powershell
$py = 'E:\Agent\af-train-env\Scripts\python.exe'          # Python with numpy/torch/Pillow
$r  = 'E:\Agent\backbone_work\bird_eye_train_c1_20261230'  # repo/workspace root (adjust to your path)

# 1) upload the candidate to tmpfs + bind-mount over /usr/sabin/sa_aed.bin, install aed_sync9 hook
& $py "$r\camera\c1_cam_setup.py" --candidate c1

# 2) regenerate r9_rearm + r9_read for this boot's dmesg, arm, and exit the service terminal
& $py "$r\camera\c1_cam_arm.py"
# after ARMED_OK: unplug USB -> point at a bird / full-screen bird image, half-press AF, wait a few seconds -> replug

# 3) read back same-job b0 frame + AedInputParam + OUT q (parse + PC comparison)
& $py "$r\camera\c1_cam_read.py" --tag c1 --outdir "$r\r9_capture_c1"

# 4) finish: unmount bind/tmpfs and verify factory MD5; aed_sync9 is cleared only by a power cycle
& $py "$r\camera\c1_cam_unmount.py"    # must print FACTORY_MD5_OK
```

Runtime thresholds (measured): `[0x64746064]=0x6464b520`; `+0x10` u16=4928 → **Tlow 0.4928**; `+0x12`=8000 → **Thigh 0.8**; `+0x14`=0 ms. Acceptance rule: `(score >= Tlow && score > prev.score) || (score >= Thigh)`; `prev.score` persists across frames.

---

## 5. Current issues and limits (C1, 2026-12-30)

| Issue | Observation |
|---|---|
| 64×64 eye windows near threshold | On the last 320×213 live frame (eye around 176,64): 64×64 score **0.490 / 0.475 < Tlow 0.4928**; 80×80=0.853, 96×96=0.997, 120×120=0.9999. The camera uses many 64×64 grid windows. |
| Wing/body false positive | Final reloaded ring maximum **0.805786 (above Thigh 0.8)**, ROI (192,160,64×64), predicted points (177.2,156.4)/(197.5,155.5), on the lower body/wing rather than the eye at (177,57). |
| OOB edge high score | Next highest **0.679703 (above Tlow)**, tag 65488, ROI (366,317,120×120), almost entirely outside the 320×213 b0 frame; the same tag produced a run of OOB windows: 0.68 / 0.206 / 0.051 / 0.032 … |
| Text/hat false locks | Observed by the user in the field; the last captured frame had no text/hat, so individual cases cannot be matched. Edge-replicated high scores reproduce the same class of problem; real text/hat hard negatives are insufficient. |
| Hardware ROI coverage | None of the latest 32 jobs in C1's first ring contained the eye center → device ring max only 0.4509; a PC scan of the same frame had 65 eye-containing windows ≥ Tlow. In round two b0 changed to 160×106 and ring max was 0.0107. |
| Burst dropout (field) | In drive-mode burst (Hi+/Hi/Mid/Lo) while moving the camera, the focus box is not on the bird eye. Possible causes: the `prev.score` gate (scores 0.49–0.8 may not refresh during bursts), 64×64 windows near Tlow, about 33 AED candidates per sweep (0.7–1.1 s), and ROI coverage. **Not yet verified by ring capture**; see `docs/已知问题与下一步.md`. |
| Single vs burst | Single shot (AF-S) finds bird eyes; bursts drop/offset the box. Dog eyes are still recognised (C1 was fine-tuned from factory weights; cats/dogs were not used as negatives, so the factory general-eye prior remains — not a bug). |

**Do not**: revert the coordinate convention to center=0; use marker as a product; hide false positives by lowering Tlow/Thigh (wing 0.8058 and OOB 0.6797 would immediately get worse); write Flash.

---

## 6. History and evidence

- R1–R4 hardware records, the R4 correction (`history/00_CORRECTION_20261230.md`), the weight-address overview and experiment task books are in `history/`.
- Important corrections: earlier claims such as "PC recognised a bird eye at 0.9936 on a b0 snapshot" and "ring IN/OUT were hard-paired by seq" were withdrawn; the R1–R4 coordinate-convention error was fixed in C1. Use `03_CURRENT_STATUS.md`, `01_REPORT_CN.md` and dated corrections in `history/` as the current source of truth.
- Dog/cat eyes remain recognisable: C1 was fine-tuned from the factory weights, cats/dogs were not negatives, and the factory general-eye capability remains.

---

## 7. Safety, compliance and disclaimer

- For interoperability and security research only; **never write Flash**; only bind-overlay files in RAM; a power cycle restores the factory state.
- `aed_sync9` hooks kernel functions and **cannot be removed with rmmod**; if the camera behaves abnormally, power-cycle it. Do not load `aed_sync8` at the same time (vtable checks will reject it).
- Candidate `.bin` files are research derivatives fine-tuned from a lawfully extracted factory `/usr/sabin/sa_aed.bin`. Sony firmware/weights remain the property of Sony; this repository does not distribute the factory file. Obtain it lawfully and follow local law.
- Content is provided as-is, without warranty; hardware risk is yours. See [DISCLAIMER.md](DISCLAIMER.md).

---

## 8. Copyright and license

- Original content (documentation, scripts, configuration, training outputs, candidate weights, etc.): © 2026 3D6P-awa (A7R3A Research Contributors), under the **A7R3A Research Non-Commercial License v1.0** (see [LICENSE](LICENSE)).
- Personal study, non-commercial research and non-profit teaching only; **commercial use, resale, paid redistribution, paywalled/members-only distribution, bundled sales or charging any fee are prohibited without written permission** (contact GitHub @3D6P-awa for commercial licensing).
- Third-party/upstream content and Sony firmware/factory weights remain under their respective owners' rights; see [DISCLAIMER.md](DISCLAIMER.md). This repository does not distribute factory firmware.

---

## 9. Related research archives

- `3D6P-awa/a7r3a-aed-dsp-re`: SA-AED recognition-chain reverse engineering, Stage74 fixed-point model, thresholds and FC_YC_FACE_INFO structure.
- `3D6P-awa/a7r3a-af-enhance`: AF enhancement hypothesis, recognition-assist notes and the RAM menu port.
- `3D6P-awa/a7r3a-shutter-sound`: electronic shutter sound research (English README).
