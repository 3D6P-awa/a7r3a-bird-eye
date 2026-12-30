# A7R3A 鸟眼 C1 对照试验参考包（给 R3 开发者）

日期：2026-12-30  
状态：PC 验证 + 真机 RAM-only 对照试验已执行；C1 坐标修复已确认，误报/ROI 尺寸问题留给下一轮 C2。

> **一句话结论**：本轮对照试验成功——坐标约定 bug（训练中心=0 vs 设备 raw=8192）已复现并修复，C1 权重加载已用标记权重真机确认，同 job PC/设备点差 ≤0.75 px；但 C1 仍不是可直接交付的“成品”：64×64 含眼窗接近阈值，并存在翅羽/画外边缘/文字与帽沿类假阳。

---

## 1. 版本与哈希（请勿混淆）

| 版本 | 用途 | 文件 | MD5 | SHA-256 |
|---|---|---|---|---|
| **C1 full ep12（最后一版/当前参考候选）** | 坐标修复验证版，可用于继续做 C2 的起点 | `candidates\bird_eye_stage74_c1_full_ep12.bin` | `b2d8b610d93e7c69cfa83e1bd9406e3f` | `124E5DCA0B7692377CBB5BAD348C71D4BD67C1B7D36D2BC99394CF8DAF9E566D` |
| marker | **仅用于加载验证**，score 恒 ≈0.9996645，不能当成品 | `candidates\bird_eye_stage74_c1_marker.bin` | `6be9a172339c4bd60655d69de8a5d4fa` | `FFA647F5B19CCEF2DF93F8EE2C00E9F19D61CDD2E8AABD3ABDA2924B710BAFEF` |
| C0 r4b_ep02 | 对照基线（中心=0 旧约定） | `candidates\bird_eye_stage74_r4b_ep02.bin` | `7e2d75179a3c100561ecf0922709a87a` | `E4238B72FE8601C7A68BD692FBF997801ECB00017DC3991F08B416A2DDE4F1C1` |
| 原版 `sa_aed.bin` | 原厂/回退基准（1,080,708 B） | 相机 `/usr/sabin/sa_aed.bin`；本机 `E:\Agent\a7r3a-research\n15_extracted\sabin\sa_aed.bin` | `4c22de8c53b0a77f63e843bd7675f401` | `A3E0D18D…2E93D` |

- C1 候选大小 1,080,708 B；78 条可写记录（72 训练张量 + 6 零角度头）；CLI verify `ok=true`、可写区外 0 改动、padding ok、int16 溢出 0。
- **最终版本是 C1 full ep12，不是 marker。**

---

## 2. 关键结果（证据摘要）

### 2.1 PC 侧坐标 bug 与 C1

- 旧目标 `raw=(u−0.5)×16384`，设备目标 `raw=u×16384`，两者相差 +8192 raw。
- C0 raw 直接套设备公式：同域 18 图/26 眼点 **44.26 格**、hit@3=0；C0 整体 +8192 raw 后精确复现历史 **3.833 格 / hit@3 46.2% / hit@5 80.8%**。
- C1（从 C0 全参数微调 12 epoch，目标统一为 `raw=u×16384`）同域留出：**3.044 格 / hit@3 65.4% / hit@5 84.6%**，score mean 0.553（10/18 ≥Tlow、7/18 ≥Thigh）。
- C1 CUB/CAM：**2.887 / 3.369 格**（C0 历史 3.016 / 3.489）。

### 2.2 真机同 job 结果（`aed_sync9`，RAM-only）

| 捕获 | 设备 score | PC 对照 | 三点差 P1/P2/P3 | 说明 |
|---|---:|---|---|---|
| factory（不挂载） | 0.0 | — | — | 角度字 −10.06° / −5.48° / −24.04°（非零） |
| C0 | 0.000412 | PC C0 0.000428（+1.57e-5） | 0.61 / 0.34 / 0.06 px | C0 真机运行、坐标偏移逐点复现 |
| marker | **0.9996643**（Q16 65514） | PC marker 0.9996645（+2.4e-7） | 0.45 / 1.83 / 0.15 px（对 PC C1） | 32/32 ring OUT 全高值，**确认加载** |
| C1 第一轮 320×213 | 0.0000610 | PC C1 0.0000600（−1.0e-6） | 0.55 / 0.53 / 0.14 px | C1 真机运行 |
| C1 第二轮 160×106 | 0.0000763 | PC C1 0.0000816（+5.3e-6） | 0.39 / 0.50 / 0.06 px | 小 b0 模式也一致 |
| C1 最终复载 | 0.0 | PC C1 0.0 | 2.27 / 2.47 / 0.0 px | 多次复载保持正确 |

- 所有捕获 `state=2`、`in_tag==out_tag`、`in_seq==out_seq`；整帧 b0（最大 320×213×2=136,320 B）与全套 AedInputParam/q 经 `/dev/mem` 读回。
- 原厂 angle 非零、候选全 0，是加载确认的弱证据，主证据为 marker 高分。

### 2.3 实拍 b0 帧上验证坐标修复

对 C1 第一张 320×213 实拍整帧（人工眼位约 197,86.5）做 16 px 步长、64..120 ROI 全图扫描：

| 模型 | 全局最高 score | 最高分点距眼 | 含眼窗最高 score | 含眼窗 ≥Tlow | 64×64 含眼窗最高 |
|---|---:|---:|---:|---:|---:|
| C0 | 0.999106 | **71.47 px** | 0.000404 | 0 | 0.000059 |
| **C1** | **0.999327** | **1.67 px** | **0.999327** | **65** | **0.805632** |

在 C0 实拍 320×213 帧（眼位约 188,22）上：C1 最高 0.999682、点距眼 4.54 px、52 个含眼窗 ≥Tlow；C0 含眼窗最高仅 0.000476、高分点偏约 73 px。  
叠加图见 `reports\hardware_images\c1_frame_scan_overlay.png`。

### 2.4 已知问题（下一轮 C2）

1. **64×64 眼窗接近阈值**：最后一张实拍帧上 64×64 眼位窗 score 仅 0.475–0.490（Tlow=0.4928）；80×80=0.853、96×96=0.997、120×120=0.9999。相机大量使用 64×64 网格时容易漏检/锁眼旁。
2. **鸟体/翅羽假阳**：最后复载的 ring 最高 0.8058（过 Thigh），ROI `(192,160,64×64)`，预测点落在鸟体/翅部而非眼。
3. **画外/OOB 窗高分**：tag 65488 的 120×120 窗 `(366,317)` 等几乎全在 b0 画外，经边缘复制后得 0.6797，多个 OOB 窗 0.05–0.68；易造成边框/文字/帽沿类误锁。
4. 用户现场还观察到“锁文字和帽子边缘”；现有文字/UI 负例未覆盖这些真实场景，建议用 `aed_sync9` 采少量失败场景整帧做硬负例。

**下一步建议（C2）**：从 C1 继续，补真实硬负例（翅羽、文字、帽沿、OOB），增加 64×64 偏心眼周正例，眼位候选优先 80–120，过滤 OOB，单眼图可试验 `--single-dual-head` 或一致性门控，再重校阈值；不要再改坐标约定。

---

## 3. 包内结构

```
00_README_FOR_R3.md             本文件
01_REPORT_CN.md                 主报告（含最终误锁诊断 §6.5）
02_HARDWARE_RUNBOOK.md          真机复现 Runbook
03_CURRENT_STATUS.md            当前情况说明（版本/真机结论/已知问题/C2 计划/分享状态）
candidates\                     C1 / marker / C0 bin + manifest + NPZ + CLI verify
work\                           C1 与 marker 的 95-op PC 权重目录
baseline_r4b_calib\             C0 ep02 checkpoint（PC 对照用）
runs\c1_full\                   C1 训练摘要/日志/metrics/params_ep12.pt
scripts\                        PC 训练/评估/导出/自检/后处理全套脚本
cap_src\                        aed_sync9.c / aed_sync9.ko / mk_r9_tools.py / build_module.py（不含旧 boot 地址生成模块）
camera\                         真机 setup/arm/read/unmount 脚本
dataset_examples\               同域标注/切分/负例示例（不含原始照片与缓存）
reports\                        指标 JSON、扫描图、硬件汇总、UI/负例结果
r9_capture_factory\            原厂 angle 基线的同 job metadata/b0/q
r9_capture_c0\                  C0 同 job
r9_capture_marker\              marker 同 job（加载确认）
r9_capture_c1\                  C1 第一轮 320×213
r9_capture_c1b\                 C1 第二轮 160×106
r9_capture_c1_final\            C1 最终复载/误锁诊断
hardware_images\                实拍 b0 与扫描叠加图
camera_logs\                    真机 setup/arm/read/unmount 日志
SHA256SUMS.txt                  包内逐文件 SHA-256
```

---

## 4. 复现方式与路径

所有脚本硬编码根路径 `E:\Agent` 与工作区 `E:\Agent\backbone_work\bird_eye_train_c1_20261230`（R4 数据/工厂权重路径也按 `E:\Agent` 布局）。要直接运行，请把包内容解压/复制回该工作区路径（或先全局修改脚本中的 `ROOT` / `R3`）。

### 4.1 PC 自检（最快）

```powershell
$py = 'E:\Agent\af-train-env\Scripts\python.exe'
$r  = 'E:\Agent\backbone_work\bird_eye_train_c1_20261230'
& $py "$r\scripts\c1_coord_selftest.py"
& $py "$r\scripts\c1_offline_selftest.py"
```

### 4.2 同域评测 / 导出 / marker

```powershell
& $py "$r\scripts\r3_same_domain_eval.py" `
  --manifest "$r\dataset\same_domain_val.csv" `
  --model "C1=ckpt:$r\runs\c1_full\params_ep12.pt" `
  --out-json "$r\reports\same_domain_val_c1.json"

& $py "$r\scripts\r3_export.py" `
  --run-dir "$r\runs\c1_full" --checkpoint params_ep12.pt `
  --out-dir "$r\candidates" --tag bird_eye_stage74_c1_full_ep12

& $py "$r\scripts\c1_make_marker.py"
```

### 4.3 训练 C1（复现配置）

- 正确坐标实现：`r3_data.grid_raw_from_uv` 为 `raw=(eye−x0)/side×16384`；翻转 `x→16384−x`；`r3_eval` 三处 target 同口径。
- 从 C0 `baseline_r4b_calib\params_ep02.pt` 初始化，`--trainable all_n0n6`，12 epoch，batch 256，lr 6e-5（N4/N5×0.25、N0–N3×0.05），warmup 0.3，weight_decay 1e-4，每 epoch 12000 样本，same-domain prob 0.4，负例权重 cam/aux/textui=4/5/4，p3 0.2，score 1.8，seed 20261273。
- 完整参数见 `runs\c1_full\train_summary.json`；原始完整训练数据/缓存（约 1.4GB）不在包内，脚本引用 `E:\Agent\backbone_work\bird_eye_train_r4_20261230\dataset`、`E:\Agent\af-train-data`、工厂权重目录等本机只读数据。

### 4.4 真机复现

按 `02_HARDWARE_RUNBOOK.md` 执行，核心命令：

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate factory|c0|marker|c1
& $py "$r\camera\c1_cam_arm.py"
# 用户拔 USB -> 对鸟图 -> 插回
& $py "$r\camera\c1_cam_read.py" --tag <tag>
& $py "$r\camera\c1_cam_unmount.py"
```

---

## 5. 真机操作必须遵守的坑

1. **绝不写 Flash**：候选只经 `/tmp_bt` tmpfs + `mount -o bind /tmp_bt/sa_aed.bin /usr/sabin/sa_aed.bin` 覆盖；测试结束卸载并核对原版 MD5。
2. **旧 `aed_sync8` 必须先真正重启清除**：`/proc/modules` 若还有 `aed_sync8`，`aed_sync9` vtable 校验会拒绝；`aed_sync8`/`aed_sync9` 均不可 rmmod（hook 留在 RAM，重启即恢复）。本轮先遇到“用户短按断电未真正重启”（`/proc/uptime` 仍为 630s），通过相机终端 `/sbin/reboot` 才真正清零（`Restarting system`）。
3. **不要复用旧 boot 地址**：`mk_r9_tools.py` 每次必须从当前轮 `aed_sync9:` dmesg 行重新生成 `r9_rearm.c/r9_read.c` 并重编；本包**故意不包含**任何已烘焙地址的 `r9_rearm/r9_read` 源/ko。
4. **USB 封装 bug（已修）**：`camera\cam_common.py::open_camera()` 必须调用 `UsbDriverList.__enter__()` 才会填充 `_drivers`；否则枚举结果为空（表现为“No devices found”，但 PnP 已显示 `ILCE-7RM3A`）。
5. **相机模式**：正常 MSC 为 PID 0D99，`ensure_service_terminal` 切到 service mode 后执行；真机实际 b0 模式见 320×213、160×106、80×53 三种（脚本按 stride×h 全帧拷贝，OOB ROI 做边缘复制）。
6. **marker 不是最终版**：`bird_eye_stage74_c1_marker.bin` 只验证加载；不要把 marker 留在相机上使用。
7. 结束清理：`c1_cam_unmount.py` 后原版 MD5 应为 `4c22de8c53b0a77f63e843bd7675f401`；相机断电重启后 RAM hook 清除。若 USB 认证失败导致重启未下发，请手动断电一次。

---

## 6. 校验

解压后在本目录执行（PowerShell）：

```powershell
Get-FileHash -Algorithm SHA256 .\candidates\bird_eye_stage74_c1_full_ep12.bin
# 应为 124E5DCA0B7692377CBB5BAD348C71D4BD67C1B7D36D2BC99394CF8DAF9E566D
Get-Content .\SHA256SUMS.txt | Select-Object -First 5
```

包内文件均为本轮实际产物或从本轮产物直接筛选复制；`SHA256SUMS.txt` 覆盖除自身外所有文件。
