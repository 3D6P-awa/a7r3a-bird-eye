# Peregrine AF · 游隼 | Sony A7R3A 鸟眼识别

[English](README.en.md) | 中文

## 游隼系列版本对照

| 系列版本 | 原名称 | 状态 |
|---|---|---|
| [Peregrine P1](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.1-c1) | `C1 full ep12` | 已在 A7R3A 上验证权重加载和坐标输出，作为对照基线 |
| [Peregrine P2](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.2-c2-offset) | `C2_offset` | 实验预发布版，强化偏心定位。实机自动对焦改善尚未确认 |
| [Peregrine P3](docs/Peregrine_P3.md) | `deep17_c1_budget` | 整图搜索强化版；独立离线评测完成，尚未实机验证 |

P1 和 P2 沿用原发布标签、文件名和 SHA-256 校验值。下文及历史报告中的 C1 和 C2_offset 分别对应 P1 和 P2。P3 是系列代号，具体训练轮次另行记录。

**Peregrine P3 离线评测**：主版在固定阈值测试中命中 5,974/7,781 张鸟图（76.78%），背景触发 327/6,644（4.92%）。同一离线测试集上的 C2 为 47.18%，C1 为 37.37%。模型尚未在 A7R3A 上验证，当前仓库也未提供 P3 可下载模型文件。详情见 [P3 模型说明与验收边界](docs/Peregrine_P3.md)。

**[Peregrine P2（C2_offset）实验版](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.2-c2-offset)** · [下载 BIN](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset.bin) · [模型说明与对照结果](docs/C2_offset.md)

在含眼裁剪上，低阈值命中率从 50.70% 提高到 57.38%。首次真机试用未感到明显改善，尚未确认 AF 引擎是否使用了新权重。C1 继续作为基线。

**下载 Peregrine P1（C1）** [v0.1-c1 Release](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.1-c1) — 直接下载 [`bird_eye_stage74_c1_full_ep12.bin`](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.1-c1/bird_eye_stage74_c1_full_ep12.bin)（1,080,708 B；SHA-256 `124E5DCA…566D`）。发布页同时附完整权重 NPZ、manifest、CLI verify 与可写键表。

**English summary** — Retraining and hardware verification of the A7R3A bird-eye autofocus model (SA-AED Stage74). C1 (full ep12) is a 1,080,708-byte `sa_aed.bin` candidate whose training/device coordinate convention has been fixed and verified on a real A7R3A (marker load confirmation, PC–device score/point parity). Same-domain holdout: mean 3.04 grid px, hit@3 65.4%, hit@5 84.6% (CUB val 2.89 px). Deployment is RAM-only (tmpfs + bind mount), never flash. It is a research candidate, not a finished product: 64×64 eye windows score low, wing/OOB/text false positives and ROI-coverage / burst-tracking drift remain. Start with [DEPLOY.md](DEPLOY.md) and [docs/已知问题与下一步.md](docs/已知问题与下一步.md). License: non-commercial research only — no commercial use, resale or paid redistribution.

**中文摘要** — A7R3A 鸟眼 AF 模型（SA-AED Stage74）的重训与真机验证。C1（full ep12）是 1,080,708 字节的 `sa_aed.bin` 候选：训练/设备坐标约定已修正并在 A7R3A 真机确认（marker 加载、PC/设备分数与点对齐）；同域留出 3.04 格、hit@3 65.4%、hit@5 84.6%（CUB val 2.89 格）。部署仅走 RAM（tmpfs + bind mount），不写 Flash。它仍是研究候选，不是成品：64×64 眼窗分数偏低、翅羽/OOB/文字假阳、实机 ROI 覆盖不足、连拍移动掉框等问题仍在。先读 [DEPLOY.md](DEPLOY.md) 和 [docs/已知问题与下一步.md](docs/已知问题与下一步.md)。许可：仅限非商业研究——禁止商用、倒卖、转售、付费再分发。

![C1 bird-eye scan overlay](hardware_images/c1_frame_scan_overlay.png)

> Sony A7R3A（ILCE-7RM3A，固件 1.00）原厂 SA-AED 动物眼部 AF 管线的鸟眼识别重训、权重导出与 **RAM-only 真机部署**。
>
> **当前状态：C1（坐标修复版）已真机确认“权重确实加载 + 坐标公式正确 + 同 job PC/设备对拍一致”，但仍不是可直接交付的成品。** 已知问题：64×64 含眼窗分数贴阈值、翅羽/体侧假阳、OOB 边缘与文字/帽沿误锁、实机 ROI 覆盖不足、驱动模式连拍移动相机时对焦框会离开鸟眼。
>
> **安全警告**：全部实验仅通过 `/tmp_bt` tmpfs + `mount -o bind` 在 RAM 覆盖 `/usr/sabin/sa_aed.bin`，**从不写 Flash**。重启相机即恢复原厂。`aed_sync9.ko` 安装后**不可 rmmod**（需断电重启清除）；旧启动地址编译的 `r9_read/r9_rearm` 模块曾导致内核崩溃、相机重启。**不熟悉流程请勿上机。**
>
> **版权与许可**：原创内容版权 © 2026 3D6P-awa（A7R3A Research Contributors），采用《A7R3A 研究非商业许可 v1.0》（见 [LICENSE](LICENSE)）：仅限个人学习、非商业研究与非营利教学；**未经书面许可禁止商用、倒卖、转售、付费再分发、付费墙/会员分发及打包销售**（商业授权请联系 GitHub @3D6P-awa）。第三方/上游内容与 Sony 权利见 [DISCLAIMER.md](DISCLAIMER.md)。

## R3 / ILCE-7RM3 适用性

- R3 v3.10 和 A7R3A 的 `sa_aed.bin` **逐字节相同**（1,080,708 B，SHA-256 `a3e0d18d…e93d`）：本仓库的 SA-AED 结构、Stage74 定点、权重布局、44B 输出映射、模型层分析方法以及 **C1 权重**均可用于 R3；**R3 上已有成功试验（社区反馈）**。
- **相机侧脚本**（`av-cam` 地址、阈值、ROI 调度、`aed_sync9/r9`、`camera/` 部署流程）按 **A7R3A fw 1.00** 编写；R3 的 `av-cam.bin` 不同，上机请使用对应的 R3 工具/流程，并参考 R3 侧的阈值与 ROI 实测。
- R3 的离线评测、V9-R2 Eye、真机眼框/连拍分析见社区仓库 [Qiliyan-Apocalypse/a7r3-bird-eye](https://github.com/Qiliyan-Apocalypse/a7r3-bird-eye)。

---

## 1. 一分钟结论

- **坐标约定 bug 已确认并修复**：旧训练目标 `raw=(u−0.5)×16384`（窗口中心=0）与设备解码 `raw=u×16384`（窗口中心=8192）相差 +8192 raw。
  - 同域留出 18 图 / 26 眼点，直接套设备公式：C0 **44.260 格 / hit@3 0% / hit@5 0%**；C1 **3.044 格 / hit@3 65.4% / hit@5 84.6%**（CUB val 2.887、CAM-aligned 3.369）。
- **权重加载已确认**：marker 权重在真机 32/32 条 OUT score ≈ **0.9996643**；原厂权重 angle 非零（−10.06° / −5.48° / −24.04°），而 C0/C1/marker 候选为 0°。
- **同 job 对拍已确认**：`aed_sync9` 能同时抓到同一 job 的整帧 b0、AedInputParam 14 字与 OUT q[0..11]（`OUT q[11] == IN p[13]`）。C0/C1 的 PC 预测与设备输出点差 ≤ 0.75 px、score 差约 1e-5。
- **实拍帧上 C1 确实能认鸟眼**：C1 在实拍 b0 帧上含眼窗最高 **0.999327**、预测点距眼 **1.67 px**（同帧 C0 含眼窗最高仅 0.000404、最高分点偏 71 px）；65 个含眼窗 ≥ Tlow。
- **但 C1 仍有明确缺陷**（详见 §5 与 `docs/已知问题与下一步.md`）：
  - 64×64 含眼窗仅 0.475–0.490，**低于 Tlow 0.4928**；80–120 才有 0.853–0.9999；
  - 翅羽/体侧假阳 **0.805786**（过 Thigh 0.8）；OOB 画外边缘 **0.679703**（过 Tlow）；用户现场还观察到锁文字/帽沿；
  - C1 第一轮实机 ring 最近 32 个 job 中**没有一个 ROI 覆盖眼中心**；同帧 PC 扫描却有 65 个含眼窗 ≥ Tlow；
  - 驱动模式连拍（Hi+/Hi/Mid/Lo）移动相机时对焦框会离开鸟眼（现场观察，机制待 `aed_sync9` ring 实测，见 `docs/已知问题与下一步.md`）。
- **P1 阶段制定的 P2 训练计划**：从 C1 checkpoint 继续，**不要改坐标约定**；做硬负例 + 64×64 偏心正例 + ROI 覆盖/单眼头/阈值校准。不要用 marker 当成品，不要靠单纯降阈值。

---

## 2. 版本与哈希

| 版本 | 定位 | 文件 | MD5 | SHA-256 |
|---|---|---|---|---|
| **C1 full ep12** | **P1 / 坐标修复验证候选 / P2 起点** | `candidates/bird_eye_stage74_c1_full_ep12.bin` | `b2d8b610d93e7c69cfa83e1bd9406e3f` | `124E5DCA0B7692377CBB5BAD348C71D4BD67C1B7D36D2BC99394CF8DAF9E566D` |
| marker | **仅用于加载验证**（score 恒 ≈0.9996645），不可当成品 | `candidates/bird_eye_stage74_c1_marker.bin` | `6be9a172339c4bd60655d69de8a5d4fa` | `FFA647F5B19CCEF2DF93F8EE2C00E9F19D61CDD2E8AABD3ABDA2924B710BAFEF` |
| C0 r4b_ep02 | 对照基线（中心=0 旧约定） | `candidates/bird_eye_stage74_r4b_ep02.bin` | `7e2d75179a3c100561ecf0922709a87a` | `E4238B72FE8601C7A68BD692FBF997801ECB00017DC3991F08B416A2DDE4F1C1` |
| 原厂 | 回退基准（**不随本仓库分发**） | 相机 `/usr/sabin/sa_aed.bin` | `4c22de8c53b0a77f63e843bd7675f401` | `a3e0d18dea450b1faf49ace7cba0ba1eb1cd3f118b88d21e076438b584a2e93d` |

- 候选均为 **1,080,708 B**；C1 含 78 条可写记录，CLI verify `ok=true`、可写区外 0 改动、padding ok、int16 溢出 0。
- **C2 起点 checkpoint**：`runs/c1_full/params_ep12.pt`（从它继续，不要从原厂重来）。
- 历史候选（仅存档、**R1–R3 真机均失败**，不要部署）：`history/candidates/bird_eye_stage74_r{1,2,3}.bin`；MD5 分别为 `9edb7ce8d88c1ec2f86ee82dc780e7e8`、`12e7f0e77f5c6b0db1100d28e9cb171f`、`534750d3fa2269676130e0455adeb88f`。
- 校验清单：`SHA256SUMS.txt`、`PACKAGE_INFO.json`；候选自带 manifest / CLI verify / int16 npz / writable_keys（在 `candidates/`）。

---

## 3. 仓库结构

```
README.md                     本文件
DEPLOY.md                     详细部署/测试操作指南（RAM-only）
00_README_FOR_R3.md           给 R3 开发者的入口说明
01_REPORT_CN.md               C1 对照试验主报告（中文）
02_HARDWARE_RUNBOOK.md        真机 runbook（2026-12-30 已执行）
03_CURRENT_STATUS.md          当前状态说明（含 PCP 指标、真机结果、问题、C2 计划）
DISCLAIMER.md                 免责声明与安全边界
candidates/                   C1 / C0 / marker 候选 bin、manifest、int16 权重、可写键
camera/                       c1_cam_setup.py / c1_cam_arm.py / c1_cam_read.py /
                              c1_cam_unmount.py / cam_common.py
cap_src/                      aed_sync9 源码与 .ko、mk_r9_tools.py（按当次 dmesg 现编）、
                              build_module.py、README_CAP_SRC.md
scripts/                      34 个脚本：Stage74 前向、训练/导出、r9 解析、PC 对照、
                              live frame 扫描、自测等
dataset_examples/             标注清单、同域 train/val、split、负例清单（示例/索引）
baseline_r4b_calib/           C0 checkpoint（params_ep02.pt + json）
runs/c1_full/                 C1 训练产物：params_ep12.pt、metrics、train.log、train_summary
reports/                      54 个报告/指标/说明（hardware_results_summary.json、扫描结果等）
hardware_captures/            真机原始捕获：factory/C0/marker/C1/C1b/C1_final + example_layers
hardware_images/              真机结果叠加图等
camera_logs/                  23 份真机 setup/arm/read/unmount 日志
work/                         C1 / marker 训练好的权重目录（manifest + 嵌套权重）
history/                      R1–R4 真机记录、R4 修正说明、权重地址总览、任务书、
                              历史候选 bin（r1/r2/r3）
docs/已知问题与下一步.md       已知问题（含连拍假设）与 C2 计划
SHA256SUMS.txt                包内校验和
```

> 说明：`cap_src/` **故意不含** `r9_rearm/r9_read` 的源码与 .ko——它们把某一次启动的 `aed_sync9` 静态地址烘焙进代码，必须在每次开机/重装 hook 后，用当次 `busybox dmesg | busybox grep 'aed_sync9:'` 行重新生成并编译（见 DEPLOY §5）。
>
> 本仓库不含原厂 `sa_aed.bin`、Sony 固件/更新包、原始训练图片、训练用大缓存，也不含扩展菜单工程或 Zig 工具链本体。

---

## 4. 如何部署（速览）

> 完整步骤、环境前置、排错与结束清理见 **[DEPLOY.md](DEPLOY.md)**。部署流程已做仓库内路径适配：脚本以仓库根目录为 C1 工作区（`camera/` 的上一级）；外部依赖可用环境变量覆盖。

```powershell
$py = 'E:\Agent\af-train-env\Scripts\python.exe'          # 有 numpy/torch/Pillow 的 Python
$r  = 'E:\Agent\backbone_work\bird_eye_train_c1_20261230'  # 本仓库/工作区根目录（按你的位置改）

# 1) 候选写入 tmpfs + bind 挂载到 /usr/sabin/sa_aed.bin，并装 aed_sync9 hook
& $py "$r\camera\c1_cam_setup.py" --candidate c1

# 2) 按当次 dmesg 现编并装 r9_rearm + r9_read，arm 后退出终端
& $py "$r\camera\c1_cam_arm.py"
# 看到 ARMED_OK → 拔 USB → 相机对鸟/全屏鸟图，半按 AF，等数秒 → 插回 USB

# 3) 读回同 job 的整帧 b0 + AedInputParam + OUT q（解析并 PC 对照）
& $py "$r\camera\c1_cam_read.py" --tag c1 --outdir "$r\r9_capture_c1"

# 4) 结束：卸载 bind/tmpfs，核对原厂 MD5；aed_sync9 需断电重启才能清
& $py "$r\camera\c1_cam_unmount.py"    # 必须看到 FACTORY_MD5_OK
```

阈值（运行期实测）：`[0x64746064]=0x6464b520`，`+0x10` u16=4928 → **Tlow 0.4928**；`+0x12`=8000 → **Thigh 0.8**；`+0x14`=0 ms。接受条件：`(score >= Tlow && score > prev.score) || (score >= Thigh)`，`prev.score` 跨帧保留。

---

## 5. 当前问题与限制（C1，2026-12-30）

| 问题 | 观测 |
|---|---|
| 64×64 含眼窗压阈值 | 最后一张实拍 320×213 帧（眼位约 176,64）：64×64 score **0.490 / 0.475 < Tlow 0.4928**；80×80=0.853、96×96=0.997、120×120=0.9999。相机大量使用 64×64 网格窗。 |
| 翅羽/体侧假阳 | 最终复载 ring 最高 **0.805786（过 Thigh 0.8）**，ROI (192,160,64×64)，预测点 (177.2,156.4)/(197.5,155.5)，落在中下部/翅部，而非眼位 (177,57)。 |
| OOB 边缘高分 | 次高 **0.679703（过 Tlow）**，tag 65488，ROI (366,317,120×120)，几乎整窗在 b0 画外（b0=320×213）；同 tag 的 OOB 窗口连续出现 0.68/0.206/0.051/0.032…… |
| 文字/帽沿误锁 | 用户现场观察；最后一帧不含文字/帽子，无法逐条对应，但 OOB/边缘复制高分已复现同类问题；真实文字与帽沿硬负例不足。 |
| 实机 ROI 覆盖 | C1 第一轮 ring 最近 32 个 job 中无任何 ROI 包含眼中心 → 设备 ring max 仅 0.4509；同帧 PC 扫描 65 个含眼窗 ≥ Tlow。第二轮 b0 变 160×106，ring max 0.0107。 |
| 连拍掉框（现场） | 驱动模式连拍（Hi+/Hi/Mid/Lo）移动相机时对焦框不在鸟眼上；可能与 `prev.score` 门控（分数 0.49–0.8 时连拍不刷新）、64×64 贴阈值、AED 约 33 候选/轮（0.7–1.1 s）与 ROI 覆盖有关。**尚未用 ring 实测验证**，详见 `docs/已知问题与下一步.md`。 |
| 单张 vs 连拍 | 单张（AF-S）能认鸟眼；连拍时掉框/偏移。狗眼仍可识别（C1 从原厂权重 fine-tune，猫狗未作为负例、原厂“眼”先验保留；不是 bug）。 |

**不要**：把坐标约定改回中心=0；把 marker 当成品；用降低 Tlow/Thigh 掩盖假阳（翅羽 0.8058、OOB 0.6797 会立刻放大）；写 Flash。

---

## 6. 历史与证据

- R1–R4 真机验证记录、R4 的撤回/更正（`history/00_CORRECTION_20261230.md`）、权重地址总览与对照试验任务书都在 `history/`。
- 重要更正：早期“PC 在 b0 快照上 0.9936 认鸟眼”“ring 的 IN/OUT 按 seq 硬配”等结论已撤回；早期 R1–R4 训练坐标约定错误已在 C1 修复。请以 `03_CURRENT_STATUS.md`、`01_REPORT_CN.md` 与 `history/` 中带日期的更正为准。
- 狗眼/猫眼仍能识别：C1 从原厂权重微调而来，训练中未把猫狗当负例，原厂通用“眼”能力仍在。

---

## 7. 安全、合规与免责

- 仅用于互操作性与安全研究；**不写 Flash**；只在 RAM 中通过 bind 覆盖文件；断电重启即恢复原厂。
- `aed_sync9` 会挂钩内核函数，**不可 rmmod**；如相机行为异常，直接断电重启；不要同时装 `aed_sync8`（vtable 校验会拒绝）。
- 候选 `.bin` 是基于自行合法提取的原厂 `/usr/sabin/sa_aed.bin` 做权重微调的研究产物；Sony 固件/原厂权重版权归 Sony 所有，本仓库不分发原厂文件；请自行合法获取，并遵守所在地法律。
- 本仓库内容按现状提供，不保证任何用途；上机风险自负。详见 [DISCLAIMER.md](DISCLAIMER.md)。

---

## 8. 版权与许可

- 原创内容（文档、脚本、配置、训练产物、候选权重等）版权 © 2026 3D6P-awa（A7R3A Research Contributors），采用 **《A7R3A 研究非商业许可 v1.0》**（见 [LICENSE](LICENSE)）。
- 仅限个人学习、非商业研究与非营利教学；**未经书面许可，禁止商用、倒卖、转售、付费再分发、付费墙/会员分发、打包销售或以任何方式收费提供**（商业授权请联系 GitHub @3D6P-awa）。
- 第三方/上游内容与 Sony 固件/原厂权重权利归各自权利人；详见 [DISCLAIMER.md](DISCLAIMER.md)。本仓库不分发原厂固件。

---

## 9. 相关研究归档

- `3D6P-awa/a7r3a-aed-dsp-re`：SA-AED 识别链逆向、Stage74 定点模型、阈值与 FC_YC_FACE_INFO 结构。
- `3D6P-awa/a7r3a-af-enhance`：AF 增强假设、识别辅助与扩展菜单移植。
- `3D6P-awa/a7r3a-shutter-sound`：电子快门声音研究（英文 README）。
