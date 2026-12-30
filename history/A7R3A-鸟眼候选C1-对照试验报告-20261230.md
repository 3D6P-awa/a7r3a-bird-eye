# A7R3A 鸟眼候选 C1 对照试验报告（2026-12-30 晚）

**状态：`PC_FIX_CONFIRMED_HARDWARE_A_B_C_CAPTURED_REMAINING_ROI_COVERAGE`。**
PC 侧坐标修复、C1 与 marker 候选、`aed_sync9` 均已完成；2026-12-30 19:31–19:45 相机接入后，已完成真机试验 A（C0/C1 权重与坐标）、B（标记加载确认、原厂 angle 对照）和 C（同 job 整帧 b0 + AedInputParam + OUT q 采集，PC/设备逐层对拍）。**标记权重加载、C0/C1 权重加载和坐标修复均已真机确认**；当前唯一剩余缺口是：C1 实机 ring 的最近 32 个候选 ROI 未覆盖鸟眼中心，导致设备未出现 ≥Tlow 的含眼窗，而用同一实拍 b0 做 PC 扫描时 C1 含眼窗可达 0.9993（64×64 含眼窗 0.8056）。全程未写 Flash；原版 `sa_aed.bin` 已通过卸载 bind 恢复（MD5 `4c22de8c53b0a77f63e843bd7675f401`）。

证据标签：`D` 文件/字节/反汇编直证；`C+` 宿主离线计算；`U` 未上真机/未验证。

---

## 1. 本轮结论

1. **D/C+：坐标约定 bug 已用同一裁剪复现并定量证明。** 旧目标 `raw=(u-0.5)*16384`（中心=0）与新设备目标 `raw=u*16384`（中心=8192）恰好相差 +8192 raw（x、y 均是）。旧 C0 `r4b_ep02` 不经修正直接套设备公式解码，同域 18 张/26 眼点平均误差 **44.26 格**、hit@3=0、hit@5=0；将 C0 输出整体 +8192 raw 后精确复现历史自洽指标 **3.833 格 / hit@3 46.2% / hit@5 80.8%**。原厂权重在设备公式下为 5.53 格、hit@3 38.5%，方向与设备约定一致。
2. **C+：C1 全参数微调候选已导出并复核。** 新工作区为 `E:\Agent\backbone_work\bird_eye_train_c1_20261230`，R4 旧工作区未改。C1 从 C0 `r4b_ep02` 继续，对 `grid_raw_from_uv`、水平翻转（`x→16384−x`）、`r3_eval` 所有 target 计算统一改为设备约定后微调 12 epoch。C1 同域留出 **3.044 格 / hit@3 65.4% / hit@5 84.6% / score mean 0.553（10/18 ≥Tlow、7/18 ≥Thigh）**，CUB/CAM 分别为 **2.887 / 3.369 格**，均优于 C0 平移或历史自洽值。导出的 bin 严格校验通过。
3. **D：标记权重真机确认加载。** `op29` 全零、`op30` 偏置 32767 → 任意输入 score=0.9996645。真机 marker 捕获 `q.score Q16=65514` = **0.9996643066**，PC marker=0.9996645451（差 2.38e-7）；marker 的 32 个 ring OUT **32/32 全部 =0.9996643**。同时 marker 候选下设备三眼点与 PC C1 预测相差仅 **0.45 / 1.83 / 0.15 px**，说明 marker 底层 C1 权重也已加载。
4. **D：`aed_sync9` 真机执行成功。** 干净重启后 `apply=0`，新地址 `0x5f55d680…`；`/dev/mem` 读回同 job metadata + 整帧 b0，实收 b0 模式包括 **320×213（136,320 B）**、**160×106（40,704 B）**与 **80×53（13,568 B，OOB ROI）**。factory/C0/marker/C1/C1 第二轮均 `state=2`、`in_tag==out_tag`、seq 一致，同 job 配对完成。
5. **D：C0/C1 权重与坐标均真机确认，剩余问题定位到 ROI 覆盖。**
   - C0 同 job：设备 score 0.000412 vs PC C0 0.000428（差 1.57e-5），三点差 **0.61/0.34/0.06 px**；C1 同 job：设备 0.000061 vs PC C1 0.000060（差 1.0e-6），三点差 **0.55/0.53/0.14 px**；第二轮 160×106 C1 三点差 **0.39/0.50/0.06 px**。两候选确实分别在设备上运行，PC 重建与设备公式逐点吻合。
   - 原厂不挂载时角度字非零：**[−10.06°, −5.48°, −24.04°]**；C0、marker、C1 捕获角度均为 **0°**（弱证据，与标记权重结论一致）。
   - C1 第一轮 ring 最近 32 个 job 中无任何 ROI 包含鸟眼中心，ring max 仅 **0.4509**（0≥Tlow）；C0 ring max 0.7643（1≥Tlow，但预测点落在画外负坐标）。对同一张 C1 实拍 320×213 帧做全图 ROI 扫描：**C1 含眼窗 65 个 ≥Tlow，最高 0.99933（预测眼点距人工眼位 1.67 px；64×64 含眼窗最高 0.8056）**；同帧 C0 含眼窗最高仅 0.000404、0 个 ≥Tlow，而 C0 高分窗预测点偏眼约 **71 px**。在 C0 实拍 320×213 帧上同样：C1 含眼窗最高 0.99968（差 4.54 px），C0 含眼窗最高 0.000476、高分点偏约 73 px。详见 §6。

---

## 2. PC 侧：坐标约定复现

### 2.1 代数与解码一致性

`scripts\c1_coord_selftest.py`（`E:\Agent\backbone_work\bird_eye_train_c1_20261230\scripts\`）检查：

- 测试点 `(x0,y0,side)=(120,80,160)`、眼点 `(200.3,111.7)`：
  - 新目标 `grid_raw_from_uv` = `(8222.72, 3246.08)`；
  - 旧中心=0 目标 = `(30.72, -4945.92)`；两者差精确 `[8192,8192]`；
  - 设备解码 `top_left + raw×side/16384` 还原 `(200.3,111.7)`，误差 `0`；
  - `head_q16_from_summary` 口径 `raw×side×4 + top_left×65536` 得 `[13126861,7320371]`，与 `round(eye×65536)` 误差 `0`；
  - 旧中心=0 raw 套设备公式解得 `(120.3,31.7)`，即 x、y 各少半窗 `-80 px`；
  - 水平翻转新约定验证 `x'=16384−x` 且 P1/P2 交换通过 `true`。

### 2.2 同域留出（18 张图 / 26 眼点）设备公式对照

| 模型/解码方式 | mean (格) | median (格) | hit@3 | hit@5 | 说明 |
|---|---:|---:|---:|---:|---|
| C0 raw 直接套设备公式 | 44.260 | 44.032 | 0.0% | 0.0% | mean dx −29.54、dy −32.83；半窗偏移 + 估计误差 |
| C0 预测整体 +8192 raw | **3.833** | 3.133 | 46.2% | 80.8% | 与历史中心=0 自洽指标逐位一致 |
| 原厂 Stage74 套设备公式 | 5.527 | 4.088 | 38.5% | 53.8% | 原厂 raw 约定方向与设备公式一致 |
| **C1 full ep12（设备约定直接解码）** | **3.044** | **2.179** | **65.4%** | **84.6%** | score mean 0.553；10/18 ≥Tlow、7/18 ≥Thigh |

- 来源：`reports\c1_coord_selftest.json`、`reports\same_domain_val_c1.json`、`reports\same_domain_val_c1_bin.json`。
- C1 checkpoint 与打包后 bin 的 18 张同域指标完全相同（3.043530975 / hit@3 0.653846 / hit@5 0.846154），确认导出回环一致。

### 2.3 修改点

- `scripts\r3_data.py::grid_raw_from_uv`：`raw=(eye−x0)/side×16384`；
- `targets_from_box` 与 `_sample_positive` 单眼双头分支：翻转从符号取反改为 `16384−x`；
- `scripts\r3_eval.py`：`build_crops_for_manifest`、`build_pair_crops`、`build_camera_val_crops` 全部改用同一 helper；
- `scripts\r3_train.py`：新增 `--optim-keys`（本轮全参数微调时未启用），checkpoint 保存全图参数，确保从 C0 初始化后冻结参数不丢失；
- 原 R4 工作区未改；C1 为新复制工作区，数据指向新副本。

---

## 3. C1 训练、导出与完整离线指标

### 3.1 训练配置

- 初始化：`baseline_r4b_calib\params_ep02.pt`（即 C0 `r4b_ep02`，MD5 `6808088d1afe80cb9cbd30bf9be61222`）。
- `trainable=all_n0n6`（72 张量：N6 30 + N4/N5 20 + N0–N3 22），角度头保持零。
- 12 epoch、batch 256、lr `6e-5`（N4/N5×0.25、N0–N3×0.05）、warmup 0.3、weight_decay 1e-4；每 epoch 12000 样本（与 R4 配方一致），同域混合概率 0.4，负例权重 cam/aux/textui=4/5/4，p3_weight 0.2、score_weight 1.8、seed 20261273。
- 训练日志：`runs\c1_full\train.log`；摘要：`runs\c1_full\train_summary.json`；逐 epoch：`metrics_ep*.json`。

### 3.2 选模指标（`runs\c1_full\metrics_ep12.json`）

| 指标 | C0 r4b_ep02（历史） | C1 full ep12 | 变化 |
|---|---:|---:|---:|
| CUB val designated mean | 3.016 格 | **2.887** | −0.129 |
| CUB val median | 2.227 格 | **2.014** | −0.213 |
| CUB hit@3 | 64.77% | **68.42%** | +3.65 pt |
| CUB hit@5 | 84.18% | **85.03%** | +0.85 pt |
| CAM-aligned mean | 3.489 格 | **3.369** | −0.120 |
| CAM-aligned median | 2.488 格 | **2.300** | −0.188 |
| CAM hit@3 | 59.21% | **61.89%** | +2.68 pt |
| CAM hit@5 | 79.43% | **81.46%** | +2.02 pt |
| local56 best-eye mean / hit@3 / hit@5 | — | **3.753 / 55.36% / 78.57%** | — |
| 同域留出 mean / hit@3 / hit@5 | 3.833（平移后） | **3.044 / 65.4% / 84.6%** | 改善 |

### 3.3 负例/误触发（PC 候选流）

| 指标（Tlow 0.4928 / Thigh 0.8） | C0 r4b_ep02 | C1 full ep12 |
|---|---:|---:|
| 主 13 帧候选 max | 0.1914 | 0.2329 |
| 主 13 帧 ≥Tlow / ≥Thigh | 0 / 0 | 0 / 0 |
| aux 8 帧 max | 0.3362 | 0.2131 |
| aux 8 帧 ≥Tlow / ≥Thigh | 0 / 0 | 0 / 0 |
| 合成文字 UI 616 窗 ≥Tlow / ≥Thigh | 2 / 2 | 2 / 1 |
| 真实 UI 压力集 123 窗 ≥Tlow | 0 | 0 |
| native-selected ROI max | 0.00122 | 0.000155 |
| CUB official neg frac>0.9 | 0.055 | 0.055 |
| CUB hard neg frac>0.9 | 0.0517 | 0.0767 |
| camera-domain val sample max | 0.0983 | 0.0832 |

- 主 13 帧 max 略升 0.0415，但仅为 Tlow 的 47%，未出现任何过阈候选；aux/真实 UI/native 指标改善。报告只把这些当作 PC 候选流指标，不当作真机触发结论。
- 全程不引用“PC 0.9936 认鸟眼”的旧撤回结论。

### 3.4 导出与哈希

- 导出命令：`r3_export.py --run-dir runs\c1_full --checkpoint params_ep12.pt --tag bird_eye_stage74_c1_full_ep12`。
- **C1 候选**：`candidates\bird_eye_stage74_c1_full_ep12.bin`
  - 大小 **1,080,708 B**
  - MD5 **`b2d8b610d93e7c69cfa83e1bd9406e3f`**
  - SHA-256 **`124E5DCA0B7692377CBB5BAD348C71D4BD67C1B7D36D2BC99394CF8DAF9E566D`**
  - 78 条可写记录（72 训练张量 + 6 零角度头）；相对原厂 changed byte count 235,377；可写区外改动 **0**；padding **ok**；int16 溢出 **0**；`verify_ok=true`。
- 候选权重目录：`work\bird_eye_stage74_c1_full_ep12_weights\`；95-op int16 NPZ 与 manifest 同目录。
- 独立 CLI verify：`candidates\bird_eye_stage74_c1_full_ep12_cli_verify.json`（`ok=true`、`errors=[]`、padding ok、可写区外 0）。
- C0 对照：`candidates\bird_eye_stage74_r4b_ep02.bin`，MD5 `7e2d75179a3c100561ecf0922709a87a`，SHA-256 `E4238B72…DDE4F1C1`（未改）。

### 3.5 仅训坐标头的诊断（未选）

先把 `(6,22),(6,23),(6,26),(6,28)` 仅这四个坐标头张量作为可优化参数，从 C0 微调（先 2 epoch、续 4 epoch、再续 6 epoch），CUB 误差从 44 格降到约 3.28 格后平台，同域留出 ep06 仍为 **5.668 格 / hit@3 15.4%**。说明单靠输出头权重学习 +8192 偏移会带来输入相关扭曲，达不到 C0 平移精度；因此改用全参数微调 C1。该分支仅保留为负结果诊断（`runs\c1_coordfix*`）。

---

## 4. 标记权重（试验 B）

- **文件**：`candidates\bird_eye_stage74_c1_marker.bin`
- **大小**：1,080,708 B；MD5 **`6be9a172339c4bd60655d69de8a5d4fa`**；SHA-256 **`FFA647F5B19CCEF2DF93F8EE2C00E9F19D61CDD2E8AABD3ABDA2924B710BAFEF`**。
- 改动：基于 C1，`n6_op29`（评分权重 100 个 int16）全零，`n6_op30`（评分偏置 4 项）由 `[24782,0,0,0]` 改为 `[32767,0,0,0]`；其余 C1 op 不变；严格校验 `ok=true`、保护区 0 改动、padding ok。
- 原理：`acc29 = hidden@0 + 32767×64 = 2,097,088`，`acc29/262144 = 8.0`，`score=sigmoid(8.0)=0.99966465`，与输入无关。
- PC 验证：26 个输入（同域 val 18 裁剪 + 全零 + 全 0x7fff 各 4）`score` 最小=最大=均值 **0.999664545**（Sony float 路径与理想值差 1e-7 量级），见 `reports\c1_marker_eval.json`。
- **真机验证（D）**：挂载 marker（MD5 `6be9…`）并 arm → 拔插鸟图后，首 job `q.score_q16=65514`（0.9996643066），32 条 ring OUT 全部 0.9996643；PC marker 0.999664545，差 2.38e-7。设备三点与 PC C1 预测差 0.45/1.83/0.15 px。**候选确实被加载，排除“共享内存旧对象复用/未加载”解释。** 因首次即加载成功，未再额外执行 AF 切换变体作为加载必需步骤。
- 候选权重目录：`work\bird_eye_stage74_c1_marker_weights\`。
- 独立 CLI verify：`candidates\bird_eye_stage74_c1_marker_cli_verify.json`（`ok=true`、`errors=[]`）。

---

## 5. aed_sync9 同 job 采集设计（试验 C）

源码与构建：`E:\Agent\backbone_work\bird_eye_train_c1_20261230\cap_src\`

- **模块**：`aed_sync9.ko`，5,016 B，SHA-256 `89515004323aa09ac2899976954ae4679a5be7e1c8ae30707722cae12692f37c`；Zig 0.13 ARM 构建；只有 `printk`、`stop_machine` 未定义；BSS 0x22920（约 138 KiB）。**真机已加载**：干净重启后 `apply=0`，本轮模块地址 `arm=0x5f55d680`、`ring_in=0x5f55d68c`、`ring_out=0x5f55e08c`、`cap_info=0x5f55ea8c`、`cap_q=0x5f55eae4`、`frame=0x5f55eb20`；`r9_rearm.ko` 按此地址现场重编，`r9_read.ko` 经 `/dev/mem` 分块读取成功（D）。
- **Hook**：沿用已验证的 AedDrv 主虚表 `+0x5c`（`0x6378db01`）与 AedDriver 副虚表 `+0x08`（`0x63d96a81`）两个槽，安装前严格比对原值；不叠加在 `aed_sync8` 上。
- **元数据 ring（总是记录，无需 arm）**：
  - IN 32×20 字：`seq`、`p[0..13]`（含 ROI 中心/宽高、b0/b1/b2 的 PA/stride/dims、`p[13]=execId`）、entry 时 `out_hits`、arm；
  - OUT 32×20 字：`seq`、entry 时 `in_hits`、q 指针、`q[0..11]`、arm、capture state。
- **one-shot 同 job 捕获（arm=1 后首个合法 IN 触发）**：
  - `g_cap_param[14]` 复制整个 AedInputParam；
  - `g_frame_b0[136320]` 复制 b0 **整帧**（w≤320、h≤213、stride≤4096，按 `stride*h` 全行字节拷贝，160×106 按 40704 B 全拷，不截 160×160 窗口）；
  - arm 转 2；OUT 时读取 q[0..11]，仅当 `q[11]==p[13]` 才写 `g_cap_q`、记 `in_seq/out_seq/in_tag/out_tag`、state=2、arm=3；之后不再覆盖；
  - `g_cap_info[8]`：`[state,in_seq,out_seq,in_tag,out_tag,frame_len,stride,dims]`。
- **reader**：`mk_r9_tools.py` 从本轮 `aed_sync9` dmesg 行（只含地址）生成 `r9_rearm.c` / `r9_read.c` 并重编，绝不复用旧 boot 地址。`r9_read.ko` 将 metadata（1314 u32）和整帧按 5 个 32 KiB kmalloc 块拷贝，只打印各块 PA；用户态 `dd if=/dev/mem` 读取后在 PC 拼回，数据不过 dmesg。reader 可安全 rmmod；`aed_sync9` 不可 rmmod。
- **PC 后处理**：
  - `r9_parse_capture.py`：解 metadata/param/q，按 b0 全帧提取 Y、ROI 64×64、保存 `b0_Y.png` / `roi_Y.png`；
  - `c1_compare_capture.py`：按设备公式将 PC C0/C1/marker/factory 的 raw 转 b0 px，与设备 `q.points_px` 比较，给 score 差；调用 `c1_layers.py` 导出 N0–N6 全部中间层（n0/n1/c24/n2/n3/n4/h4_14/f42/b18/n5_a/n5_b/y42/y18/f60/n6_branches/feat_pre/feat_se/hidden100/score_acc29/score）到 `layers_*.npz`；
  - 已用合成 metadata/全帧验证解析与比较脚本能跑通；`c1_layers.forward_layers` 与 `Stage74Torch.forward(return_details=True)` 在 f42/f60/feat_pre/feat_se/hidden100/score_acc29 上 max abs diff 全 0。
- **控制脚本**（`camera\`）：`c1_cam_setup.py`（候选 RAM 挂载 + 装 hook，自动跳过已加载 module）、`c1_cam_arm.py`（按现行 dmesg 地址重编并装 rearm，退出终端）、`c1_cam_read.py`（读 reader 各块、解析、PC 比较）、`c1_cam_unmount.py`（卸 bind/tmpfs、核对原版 MD5）。**均已对真相机执行**；首轮发现并修复了 `cam_common.open_camera()` 漏掉 `UsbDriverList.__enter__()` 的封装 bug；另发现旧 `aed_sync8` hook 须先通过相机 `/sbin/reboot` 真正重启清除后才能装 `aed_sync9`，本轮已按此执行。

---

## 6. 真机试验结果（A/B/C）

### 6.1 执行条件

- 先通过终端 `/sbin/reboot` 真正重启相机（`/proc/uptime` 由 630 s 归零，旧 `aed_sync8` 清除），再运行 `c1_cam_setup.py --candidate factory` 安装 `aed_sync9` → **`apply=0`**；本轮模块地址 `arm=0x5f55d680`、`ring_in=0x5f55d68c`、`ring_out=0x5f55e08c`、`cap_q=0x5f55eae4`、`frame=0x5f55eb20`（每次由 dmesg 重新生成 rearm/read 源码并重编）。
- 同一启动内依次 RAM bind 挂载：`factory（不挂载）→ C0（7e2d…）→ marker（6be9…）→ C1（b2d8…）→ C1 第二轮`。每次挂载前核对 `/tmp_bt/sa_aed.bin` 与 `/usr/sabin/sa_aed.bin` MD5，bind 成功后才 arm；每轮由用户拔 USB → 对电脑全屏鸟图运行 → 插回，`c1_cam_read.py` 经 `/dev/mem` 分块读回。
- 结果：所有捕获 `state=2`、`in_tag==out_tag`、`in_seq==out_seq`（同 job 标签/序列配对），整帧 b0 与 param、q 均完整读回（数据不过 dmesg）。
- 结束后执行 `c1_cam_unmount.py`：`/proc/mounts` 无 `sa_aed`，原版 MD5 **`4c22de8c53b0a77f63e843bd7675f401`** 复核 `FACTORY_MD5_OK`，终端退出。随后自动重启用例因 USB 认证未下发，RAM 中 `aed_sync9` hook 仍在，需用户对相机断电一次清除（不影响原版使用）。

### 6.2 同 job 真机采集汇总

| 捕获 | 挂载权重 | b0/stride | ROI (cx,cy,rw,rh) | tag in/out | 设备 score | PC 对应预测 / 差 | 三点差 P1/P2/P3 (px) | ring max / ≥Tlow | 设备 angle |
|---|---|---|---|---|---:|---|---|---:|---|
| factory | 原版不挂载 | 320×213 / 640 | 128,64,64,64 | 29 / 29 | 0.0 | — | — | 0.0 / 0 | **−10.06°, −5.48°, −24.04°** |
| C0 | r4b_ep02 | 320×213 / 640 | 32,96,64,64 | 35 / 35 | 0.000412 | C0 0.000428（+1.57e-5） | 0.61 / 0.34 / 0.06 | 0.7643 / 1 | 0,0,0 |
| marker | C1+score标记 | 80×53 / 256 | 20,26,64,64（OOB） | 2 / 2 | **0.9996643** | marker 0.9996645（+2.4e-7） | 0.45 / 1.83 / 0.15（对 PC C1） | **0.9996643 / 32/32** | 0,0,0 |
| C1 第一轮 | C1 full ep12 | 320×213 / 640 | 256,160,64,64 | 60 / 60 | 0.0000610 | C1 0.0000600（−1.0e-6） | 0.55 / 0.53 / 0.14 | 0.4509 / 0 | 0,0,0 |
| C1 第二轮 | C1 full ep12 | 160×106 / 384 | 32,96,64,64 | 13 / 13 | 0.0000763 | C1 0.0000816（+5.3e-6） | 0.39 / 0.50 / 0.06 | 0.0107 / 0 | 0,0,0 |

**读法：**

- **加载确证（试验 B）**：marker 设备 score Q16=65514，与 PC marker 差 2.4e-7；marker 的首 job score 与全部 32 条 ring OUT 均为 0.9996643。它排除了“候选没加载 / 共享内存复用旧权重”的解释。marker 下设备三点与 PC **C1** 预测只差 0.45/1.83/0.15 px，进一步说明 C1 坐标头也在设备上生效。
- **C0 真机运行**：设备输出点与 PC C0（用设备公式 `top_left + raw×side/16384` 解码）差 0.61/0.34/0.06 px，score 差 1.57e-5；证明设备确在跑 C0，且 **C0 raw/坐标约定与设备公式的偏差已被逐点复现**。
- **C1 真机运行**：两轮设备点与 PC C1 分别差 0.55/0.53/0.14 px 与 0.39/0.50/0.06 px；score 差 1.0e-6、5.3e-6。设备端已切到 C1，且 OOB ROI（80×53 b0 上 ROI 20,26,64,64）与 160×106 小 b0 的 PC 重建仍与设备高度一致。
- **原厂 angle 基线（试验 B 弱证据）**：原厂不挂载角度字非零（−10.06°, −5.48°, −24.04°）；三个候选捕获角度全为 0°。与 marker 主证据独立方向一致。
- **C0 ring 的 0.7643**：来自窗预测点在画外负坐标（约 −13,−14），并非鸟眼；C1 第一轮 ring max 0.4509 <Tlow，0 个过阈。

### 6.3 实拍 b0 全帧 PC 扫描（回答“C1 是否有眼框”）

对 `aed_sync9` 实拍的两张 320×213 整帧 Y，用 16 px 中心步长、64..120（步长 8）ROI 网格（每帧 2080 个候选）分别跑 C0/C1，并按设备公式解码。人工眼位由放大网格读出：C1 实拍帧约 (197, 86.5)，C0 实拍帧约 (188, 22)。

| 实拍帧 | 模型 | 全局最高 score | 最高分点距眼 | 眼预测 ≤8 px 的窗口最高 score | 含眼窗 ≥Tlow 个数 | 64×64 含眼窗最高 score |
|---|---|---:|---:|---:|---:|---:|
| C1 第一轮 320×213 | C0 | 0.999106 | **71.47 px** | 0.000404 | 0 | 0.000059 |
| C1 第一轮 320×213 | **C1** | **0.999327** | **1.67 px** | **0.999327** | **65** | **0.805632** |
| C0 实拍 320×213 | C0 | 0.999424 | **73.17 px** | 0.000476 | 0 | 0.000356 |
| C0 实拍 320×213 | **C1** | **0.999682** | **4.54 px** | **0.999682** | **52** | **0.912315** |

- 叠加图：`reports\hardware_images\c1_frame_scan_overlay.png`（同一帧：绿框=C1 0.9993 窗，红十字=C1 预测点落在鸟眼，黄圈=人工眼位；蓝框=C0 0.9991 窗，橙十字=C0 预测点偏出画面约 71 px）。
- 这直接验证坐标修复：**同一实拍 b0 上，C1 高分时坐标落在鸟眼；C0 高分时坐标整体偏约 71–73 px，反而含眼窗分数只有 4e-4 且 0 个过阈。** C1 即使在 64×64 含眼窗也能达到 0.806/0.912。
- 因此，C1 在最近 32 个实机 ring 中未出现 ≥Tlow 的观察，不是“权重没加载”或“坐标约定不对”，而是**相机当轮评估的 ROI 没有覆盖眼中心**（C1 第一轮 ring 列出的最后 32 个 ROI 中没有任何一个包含眼位 (197,86)；第二轮相机又切到 160×106，ring max 0.0107）。下一步应针对候选 ROI 生成/搜索网格覆盖与 320×213 模式保持，而不是继续改坐标头或 marker。

### 6.4 清理与边界

- 本轮真实挂载均只在 `/tmp_bt` tmpfs + bind 覆盖，已全部卸载并核对原版 MD5；未写 Flash。
- 未执行 Flash 擦写；未在真实相机执行任何写 Flash 的网络/升级命令。
- `aed_sync9` 不可 rmmod；当前相机 RAM hook 需断电重启清除（卸载已完成，原版行为已恢复）。
- 真机采集原始文件保存在 `r9_capture_factory/`、`r9_capture_c0/`、`r9_capture_marker/`、`r9_capture_c1/`、`r9_capture_c1b/`；汇总在 `reports\hardware_results_summary.json`。

### 6.5 复载 C1 与误锁模式诊断（19:48–19:54）

用户复核时再次载入最终 C1，并报告现场表现：“偶尔会锁鸟眼旁边”“也会锁文字和帽子边缘”。本轮追加读取了 2 次同 job 数据：

- **再次确认加载/坐标**：重载后首次捕获 `in_tag=out_tag=51`、seq=1776、score=0；PC C1 三点与设备差 2.27 / 2.47 / 0.0 px。此前一轮 seq=0 捕获 PC C1 score 差 1.28e-5、点差 0.72 / 0.75 / 0.10 px。C1 权重与坐标在多次重载后保持正确。
- **最后一轮 ring（seq 14343–14374）**：
  - 最高 **0.805786（≥Tlow、≥Thigh）**：tag=58，ROI `(192,160,64×64)`，预测 P1/P2≈`(177.2,156.4)/(197.5,155.5)`，落在鸟体中下部/翅部而非鸟眼（该帧人工眼位约 `(177,57)`）；这是与“锁眼旁/锁身体”相符的假阳。
  - 次高 **0.679703（≥Tlow）**：tag=65488，ROI `(366,317,120×120)`，top-left=(306,257)，几乎整窗在 b0 画外（b0=320×213），预测点 `(342,311)/(385,308)` 也在画外；相同 tag 的多个 120×120 画外窗口连续出现（0.68/0.206/0.051/0.032…），说明 **OOB 边缘复制输入可产生高分**，是边框/文字/帽沿类误锁的重要来源。
  - 本轮 ring 还有 2 个 ≥Tlow、1 个 ≥Thigh；两次后续捕获的 ring 最大为 0.264 与 0.806，说明实机得分对具体帧/ROI 很敏感。
- **同一张最后一轮 b0（seq1776 首 job 帧）上 PC C1 眼位 ROI 尺寸扫描**（眼位约 176,64）：

  | ROI 尺寸 | 64×64（芯 160/176） | 80×80 | 96×96 | 120×120 |
  |---|---:|---:|---:|---:|
  | C1 score | 0.490（160,64）/ 0.475（176,64） | **0.8526** | **0.9969** | **0.99987** |

  即：**64×64 含眼框刚好压在 Tlow 0.4928 下方，80×80 起即可稳定过阈**。相机目前大量使用 64×64 网格窗，眼睛稍微不居中/偏一格就会落到“眼旁”或漏检；而模型对羽毛纹理、亮暗边缘、文字/帽沿等硬负例仍缺少抑制，导致偶发高分假阳。

**诊断结论（C+）：**

1. 当前问题**不再是坐标约定或加载**；C1 已通过多次真机同 job 逐点验证。
2. “锁眼旁”主要来自：64×64 窗尺寸偏小/眼位偏心时 score 处于阈值边缘，加上模型对鸟体纹理的假阳；分辨率更高的 ROI（80–120）能达 0.85–0.9999。
3. “锁文字/帽子边缘”主要来自：真实文字与帽沿硬负例不足，以及画外/边界 120×120 窗经边缘复制后得到 0.68 高分；现有 616 个合成 UI 窗与 123 个真实 UI 压力窗未覆盖这些新场景。
4. 下一轮建议做 **C2 数据/头修正**而非继续改坐标：
   - 先用 `aed_sync9` 采集“文字/帽子/边框/羽毛”失败场景的整帧 b0（同类场景少量即可），挖掘 C1 score 高窗作为硬负例；
   - 对 64×64 眼周窗补采样，或让候选提案优先使用 80–120 的眼中心窗；
   - 对单眼图限制未观测眼头输出/加一致性门控，降低“眼旁点”；
   - 对画外/OOB 候选做过滤或加入 OOB 负例，再重新校准 score 与 Tlow/Thigh。
5. 本轮结束已卸载 bind/tmpfs、原版 MD5 复核 `FACTORY_MD5_OK`；自动重启再次因 USB 认证失败未下发，RAM hook 需相机断电一次清除。

---

## 7. 文件索引

### 新工作区（全部 PC/新脚本/输出）

`E:\Agent\backbone_work\bird_eye_train_c1_20261230\`

- 报告/运行手册：`reports\c1_summary.json`、`HARDWARE_RUNBOOK.md`
- 坐标自检：`scripts\c1_coord_selftest.py`、`reports\c1_coord_selftest.json`
- C1 训练：`runs\c1_full\`（`train.log`、`train_summary.json`、`metrics_ep12.json`、`params_ep12.pt`）
- C1 导出：`candidates\bird_eye_stage74_c1_full_ep12.bin`、`_manifest.json`、`_writable_keys.json`、`_weights_int16.npz`、`work\bird_eye_stage74_c1_full_ep12_weights\`
- 标记权重：`candidates\bird_eye_stage74_c1_marker.bin`、`_manifest.json`、`_weights_int16.npz`、`work\bird_eye_stage74_c1_marker_weights\`、`reports\c1_marker_eval.json`
- 同域/候选流：`reports\same_domain_val_c1.json`、`reports\same_domain_val_c1_bin.json`、`reports\camera_stream_metrics_c1.json`
- 模块源码/构建：`cap_src\aed_sync9.c`、`cap_src\aed_sync9.ko`、`cap_src\mk_r9_tools.py`（按本轮 dmesg 地址现场生成并编译 `r9_rearm.ko` / `r9_read.ko`；测试地址产物已清理）
- 真机脚本：`camera\cam_common.py`、`c1_cam_setup.py`、`c1_cam_arm.py`、`c1_cam_read.py`、`c1_cam_unmount.py`
- 采集后处理：`scripts\r9_parse_capture.py`、`scripts\c1_compare_capture.py`、`scripts\c1_layers.py`
- 真机证据汇总：`reports\hardware_results_summary.json`、`reports\factory_capture_parsed.json`、`reports\c0_capture_compare.json`、`reports\marker_capture_compare.json`、`reports\c1_capture_compare.json`、`reports\c1b_capture_compare.json`
- 真机原始捕获：`r9_capture_factory\`、`r9_capture_c0\`、`r9_capture_marker\`、`r9_capture_c1\`、`r9_capture_c1b\`、`r9_capture_c1_final\`（各含 `r9_meta.bin`、`r9_frame.bin`、`b0_Y.npy/png`、`capture_parsed.json`）
- 真机实拍帧扫描：`scripts\c1_live_frame_scan.py`、`reports\live_frame_scan_c1_capture.json`、`reports\live_frame_scan_c0_capture.json`、`reports\hardware_images\c1_frame_scan_overlay.png`、`reports\hardware_images\*_b0.png`
- 真机日志：`camera\setup_*.log`、`camera\arm_*.log`、`camera\read_*.log`、`camera\unmount.log`
- 离线一致性自检：`scripts\c1_offline_selftest.py` → `reports\c1_offline_selftest.json`（`all_ok=true`）：核对 C 常量 320×213/ring 32×20、reader 1314 字 metadata 与 5 个 32 KiB frame 块、合成同 job 捕获解析（tag 相等、score 0.9996645、0.25° angle、32×64 ROI Y）、C1/marker bin 哈希与 CLI verify、报告核心数值。

### 对照/只读

- C0 候选：`candidates\bird_eye_stage74_r4b_ep02.bin`（新工作区副本；原 R4 路径只读）
- 原版 `sa_aed.bin`：`E:\Agent\a7r3a-research\n15_extracted\sabin\sa_aed.bin`
- B 包：`E:\Agent\另一位R3开发者B协助\文件2\BirdEye-Share-310\`（只读参考，未打包进候选）

---

## 8. 边界声明

本轮完成 PC 离线计算、本地文件生成、内核模块编译，以及接入真实相机后的 RAM-only A/B/C 试验。相机侧只使用 `/tmp_bt` tmpfs、`mount -o bind` 与 RAM hook；未写 Flash，未执行升级/固件写入。试验结束已卸载 bind/tmpfs 并核对原版 MD5；RAM 中 hook 需断电重启清除（已尝试自动重启但因 USB 认证未下发，用户断电一次即可）。报告所有真机数值均来自本轮 `aed_sync9` 实际采集的 `r9_meta.bin`/`r9_frame.bin` 与 `/dev/mem` 回读，不包含推测或旧结论。
