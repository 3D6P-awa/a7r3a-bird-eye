# A7R3A 鸟眼重训 — 对照试验任务书（新会话入口，2026-12-30 晚）

> 新会话先读本文件；再按「§1 必读资料」补读；所有路径在 `E:\Agent`。

## 0. 本次会话目标（一句话）

在同一台 A7R3A 上做**对照试验**，验证并修复本轮发现的**坐标约定 bug**（训练目标中心=0 ↔ 硬件解码中心=8192），并确认“挂载候选后设备是否真的加载了新权重”；若仍无解，用新的采集模块取“同 job 整帧 b0 + ROI + score”做 PC/设备逐层对照。

---

## 1. 必读资料（按顺序）

1. 本任务书。
2. `E:\Agent\A7R3A-权重地址总览-R4训练小结-20261230.md`
3. `E:\Agent\A7R3A-鸟眼候选R4-真机验证记录-20261230.md`
4. `E:\Agent\A7R3A_R4_share_20261230\00_CORRECTION_20261230.md`（**重要**：撤回了“PC 0.9936 认鸟眼”）
5. B 开发者包：`E:\Agent\另一位R3开发者B协助\文件2\BirdEye-Share-310\README.md` + `PORTING.md`
6. 需要时：`E:\Agent\backbone_work\bird_eye_train_r4_20261230\scripts\r3_data.py`（`grid_raw_from_uv`）、`stage74_torch.py`（`forward`/head）、`E:\Agent\backbone_work\a7r3a_replicate_eval_20261229.py`（`head_q16_from_summary`）

---

## 2. 已确认事实（别重复踩坑）

### 相机 / 阈值 / RAM-only
- A7R3A（ILCE-7RM3A，FW 1.00）；原版 `/usr/sabin/sa_aed.bin` = 1,080,708 B，MD5 `4c22de8c53b0a77f63e843bd7675f401`，SHA-256 `A3E0D18D…2E93D`；本地副本 `E:\Agent\a7r3a-research\n15_extracted\sabin\sa_aed.bin`。
- 运行时阈值：`[0x64746064]=0x6464b520`，`+0x10` u16=4928 → **Tlow=0.4928**；`+0x12`=8000 → **Thigh=0.8**；`+0x14`=0。测试前后复核未变。
- 测试：tmpfs `/tmp_bt` → 写候选 → `mount -o bind /tmp_bt/sa_aed.bin /usr/sabin/sa_aed.bin`（**绝不写 Flash**）；退出服务终端 → 拔 USB 测试 → 插回读数据；**重启即恢复原版**。
- 每次开机模块数据地址由 dmesg 给（本轮曾 `arm_va=5f56c8b0`、`ring_in=5f56c9ac`、`ring_out=5f56cdac`、`param=5f56c8c4`、`snap_info=5f56c96c`、`snap_px=5f56d5b4` 等；**每次可能变化，必须现读现编**）。
- **曾因用旧开机地址的 `rdring8b.ko` 导致内核异常、相机重启**。现在必须用 `backbone_work\mk_rdring8c.py` 按本轮 `r4_sync_dmesg.txt` 重编 `rdring8c.ko`（zig 0.13，需设 ZIG_LOCAL_CACHE_DIR/ZIG_GLOBAL_CACHE_DIR/TMP 到可写目录，否则 AccessDenied）。

### R4 真机测试（候选 r4b_ep02）
- 候选：`E:\Agent\backbone_work\bird_eye_train_r4_20261230\candidates\bird_eye_stage74_r4b_ep02.bin`，1,080,708 B，MD5 `7e2d75179a3c100561ecf0922709a87a`，SHA-256 `E4238B72FE8601C7A68BD692FBF997801ECB00017DC3991F08B416A2DDE4F1C1`。
- 用户观察：**动物眼部AF 关→正常；开→锁文字/照片边框/背景；鸟图全屏→锁背景、不锁鸟**。
- ring（OUT 自带 score 的最大值，各轮 32 条窗口）：0.3299 / 0.0341 / 0.0121 / 0.0029 → **全部 < Tlow 0.4928**；角度字全 0。
- ring 的 IN/OUT 配对旧解析有错（按 seq 直接配），已撤回“score↔ROI”关联；**ring 每方向只留 32 条、dmesg 打印会被截断**。
- 快照（`r4_snap.bin` 51200 B，160×160 UYVY；来自 b0 160×106、y0=16；有效 window 行 0..89 ↔ b0 行 16..105）：
  - 之前“PC 0.9936 认鸟眼”**已撤回**：① 高分窗口含 16 行人工填充；② 快照 job 本身是低分候选 (64,96,64)=0.0064；③ 不是同一任务。
  - 真实行重扫（s=64/72/80/88，2310 个含眼窗口）：最高分 0.9990 的预测落在 (84,50)=翅膀（假阳）；**“预测距眼 ≤8px”的 249 个候选里最高只有 0.1735，0 个 ≥Tlow**。

### ★ 本轮新发现（对照核心）：训练目标坐标约定与设备解码不一致
- 我们 R3/R4 训练目标（`r3_data.py::grid_raw_from_uv`）：`raw = (u−0.5)×16384` → **中心=0，边缘 ±8192**。
- 硬件/原厂解码（`a7r3a_replicate_eval_20261229.py::head_q16_from_summary`）：
  `points_q16 = h × roi_dim × 4 + top_left × 65536` → 等价于 `x = top_left + h×side/16384`，即 **raw=0 在窗口左上角、中心 raw=8192**（R1 时用它对 13 个同帧样本与真机 w0 对齐到 1.37 px）。
- B 的 PORTING 公式完全一致：`coordinate_Q16 = center*65536 + (raw_int16 − 8192) × 4 × side`，并明确警告“如其他项目将窗口中心定义为 raw=0，直接沿用本式会产生半个窗口的偏移”。
- **推论**：R1–R4 训出的眼点头输出是中心=0 约定 → 设备解码会整体差 **+8192 raw（半窗：32/64 格 = 0.5×side px）**。
- 注意：① **坐标 bug 不解释 score≈0.003**（score 头独立）；② 我们所有离线评测（同域 val、CUB）都在“中心=0”自洽空间里算误差，所以此前看不出来；修好坐标系后这些数字应保持不变（把 target 也 +8192 即可）。

### 坐标修正的可行性（已核查）
- 想用“改 bias”快速补 +8192：**不可行**（int16 会溢出）：
  - p1/p2 头 op23（head: bs=6, os=7 → Δout=Δbias_code/2），需要每个 bias +16384；当前 bias code = [11751, 12268, 18365, 12475]，其中 18365+16384=34749 > 32767 溢出。
  - p3 头 op28（bs=5, os=7 → Δout=Δbias_code/4），需要 +32768 → 直接溢出（当前 [26545, 31606, 0, 0]）。
- **可行路线**：① 改训练目标 `raw = u×16384`（即 +8192）重训坐标头（可从 r4b ep02 继续微调或从头按 R4 配方再训）；② 或重构 head（改权重/再加偏移）；③ 或把 B 的 V4 当作另一条基线（N6-only，需按其 layout 打完整 bin）。
- 修正后验证：用设备公式（top_left + raw×side/16384）对同域 val 算 eye 误差（应与此前 center-0 自洽评测数值一致）。

### B 的包（可参考）
- `E:\Agent\另一位R3开发者B协助\文件2\BirdEye-Share-310\`（`bird_eye.py`、`weights/v4,v5,v6.npz`、`layout.json`、`expected.json`、`synthetic_*.npy`、`metrics.csv`、`README/PORTING`）。
- 自测已过：`python bird_eye.py --test` → PASS v4/v5/v6；带 `--base` 原版 sa_aed.bin → stock/v4/v5/v6 的 N5、Y64 全 PASS。
- 它的公式：`score=sigmoid(acc29/262144)`；`grid64=raw/256`（中心 32）；仅 **N6（S7）** 重训（5 组 5×5 卷积等）；指标：同误报全图 /850 原厂 8→V4 313，固定 0.60 全图 71→380，背景误报 153→88/27330。
- 它的提醒（与我们现状高度相关）：**共享内存单元加载模型可能复用先前已就绪的对象**（提交地址相同不能确认权重版本）；窗口执行标签跨轮复用；不同帧同编号只能做几何对照。

---

## 3. 对照试验设计

### 试验 A — 坐标对照（必做）
- 组 C0（对照）：`r4b_ep02` 原样（中心=0 约定）。
- 组 C1（修正）：以 `raw=u×16384` 为目标重训/微调后的候选（优先）；如走 head 重构或 B 的 V4 也要单列一组。
- 先用 PC 按**设备公式**解码复核 C0/C1 的同域 val（18 张/26 眼点、CUB val）：
  - 预期 C0 用设备公式解码会整体偏 0.5×side；C1 应恢复到与此前“中心=0 自洽评测”相同水平（r4b_ep02 历史：3.83 px / hit@3 46.2% / hit@5 80.8%）。
- 真机：同一鸟图场景，分别挂 C0、C1；读 OUT 的 q[2..7]（设备解码后的 Q16 坐标）与 q[1]（score）：
  - 若 score 仍全 < Tlow → 看不到眼框，但 q[2..7] 坐标仍可比较（C0 应整体偏半窗、C1 应对）。
  - 若 C1 有候选 ≥Tlow → 看眼框是否落在鸟眼上。

### 试验 B — 权重加载确认（必做）
- 造**标记权重**：把 score 头输出偏置拉到很高（如 op30 偏置加大值 → 任意输入 score≈1）。设备若报高分 = 候选确实在跑；仍报低分 = 没加载 / 被共享内存旧对象复用。
- 变体对照：挂载后**不切 AF**读一次；菜单切“动物眼部AF 关→开”读一次；切人眼/动物眼模式再读一次。
- 另外：原厂（不挂载）时读 ring 的角度字——若原厂 angle≠0、候选 angle=0，则 angle=0 是“候选在跑”的弱证据（B 的 PORTING 提到共享内存复用，故以标记权重为准）。
- 参考 B 的提醒：加载可能复用旧对象；可试“切模式/reload 触发点”看是否生效。

### 试验 C — 同 job 输入一致性（建议，需写 aed_sync9）
- 新 hook（aed_sync9）：**整帧 b0**（160×106 或 320×213 全部行，别截 160×160 窗口）+ 同 job AedInputParam(ROI、b0/b1/b2 pa/stride/dims) + 同 job OUT q[0..11] + 同源 IN/OUT 配对 id；数据存内存由 reader 经 /dev/mem 读（**不走 dmesg**）。
- 流程：arm → 拔 USB → 对鸟图全屏 → 等一个 job 抓齐 → 插回 → 读 → PC 按该 ROI 重建 64×64 → 与设备 score 比 → 逐层（N1–N5 → N6/SE → hidden100 → score）。

---

## 4. 建议执行顺序（新会话）

1. 读 §1 必读资料（按顺序）。
2. **PC 侧**：印证坐标 bug（写小测试：同 crop，target 中心=0 vs 设备公式）；然后做 C1：改 `grid_raw_from_uv` 为 `u×16384`（同时把 eval/解码的目标与 `head_q16_from_summary` 口径对齐），从 r4b ep02 继续微调或按 R4 配方再训，导出候选并复核同域 val/CUB。
3. 造标记权重（score 偏置拉高）＋原厂 angle 对照方案。
4. 相机接上后：**试验 A + 试验 B**（一次会话内做完最好；读 ring 前后比照）。
5. 若 score 仍全低 → **试验 C**：写 aed_sync9（整帧 b0 + 同 job 配对），再 PC/设备同输入逐层。
6. 结论整理更新到报告；**不要写 Flash**。

---

## 5. 禁止 / 注意

- 不要引用“PC 0.9936 认鸟眼”的旧结论（已撤回）；ring 的 0.0029/0.0121 只说 OUT score 低（未过阈），不代表模型好坏。
- 不要复用旧 boot 的模块地址；每次都得 `mk_rdring8c.py` 重编。
- dmesg 截断 + ring 32 条独立计数 → 旧 `r4_ring_parsed.csv` 的 IN↔OUT 配对不可用；新 sync9 用同源 id 配对。
- B 提醒：共享内存加载可能复用旧对象；普通窗口执行标签跨轮复用。
- 相机重启会清掉 RAM 挂载与 hook → 需要重新 `r4_setup2.py`（挂载+candidate+insmod aed_sync8）→ `r4_arm_exit.py`（arm+退出终端）。
- 卡住时回到“最小验证”：先确认权重加载（标记权重）与坐标约定（C0 vs C1），再谈同 job 输入。

---

## 6. 关键路径索引

### R4 工作区
`E:\Agent\backbone_work\bird_eye_train_r4_20261230\`
- `scripts\`：`r3_data.py`（`grid_raw_from_uv`、`targets_from_box`、`warp_source_crop_x64`）、`stage74_torch.py`、`r3_stage74.py`、`r3_train.py`、`r3_export.py`、`r3_same_domain_eval.py`、`r3_camera_eval.py`、`r3_eval.py`、`r3_pack.py`、`r3_same_domain.py`
- `runs\r4b_calib\params_ep02.pt`（MD5 `6808088d1afe80cb9cbd30bf9be61222`）、`runs\r4a_sd\...`
- `init\r3a_calib4_ep01.pt`（R3-final，MD5 `cb9b3d7eff961f62fd5ef882cb3caefb`）
- `candidates\bird_eye_stage74_r4b_ep02.bin`（+ manifest/npz）
- `dataset\a7r3a_annotations_r4_clean.json`（32 张正样本）、`same_domain_train.csv`（14）、`same_domain_val.csv`（18）、`split_crossday.json`
- `reports\`：same_domain_val_r4a.json / r4b.json、camera_stream_metrics_r4a/b.json、sim_camera_candidates_r4.json、predictions CSV 等
- `work\gray_cache_train_r4.pkl`（R4 缓存）

### 关键脚本
- R1 一致性：`E:\Agent\backbone_work\bird_eye_train_20261229\scripts\03_consistency_test.py`
- `head_q16_from_summary`：`E:\Agent\backbone_work\a7r3a_replicate_eval_20261229.py`
- 相机测试：`E:\Agent\backbone_work\r4_setup2.py`、`r4_arm_exit.py`、`r4_ring_read.py`、`r4_snap_read.py`、`r4_thr_recheck.py`、`r4_unmount.py`、`mk_rdring8c.py`
- 内核模块源：`E:\Agent\backbone_work\a7r3a_cap_src\`：`aed_sync8.c`、`r4_dump_snap.c`、`r4_rearm.c`、`rdring8c.c`、`build_module.py`（zig 0.13：`E:\Agent\a7r3a-research\tools\zig-windows-x86_64-0.13.0\zig.exe`）
- 共享包：`E:\Agent\A7R3A_R4_share_20261230\` 与 `E:\Agent\A7R3A_R4_share_20261230.zip`（含 `00_CORRECTION_20261230.md`）
- B 包：`E:\Agent\另一位R3开发者B协助\文件2\BirdEye-Share-310\`

### 本轮中间文件
- `E:\Agent\backbone_work\r4_snap.bin`（51200 B UYVY）、`r4_snap_Y.npy`、`r4_snap_Y.png`、`r4_snap_head*.png`
- `E:\Agent\backbone_work\r4_ring_dump.txt`、`r4_sync_dmesg.txt`
- `E:\Agent\backbone_work\r4_snap_fix.py` / `r4_snap_fix2.py` / `r4_snap_eyecheck.py`（真实行重扫；结果：max eye-close score 0.1735）
- `E:\Agent\backbone_work\r4_coord_convention_test.py`（本轮的 factory/r4b raw 对照测试，需修正 x 形状为 [1,1,64,64] 才跑通）

---

## 7. 一句话交付给新会话

> 先读本文件；核心任务 =（1）修坐标约定（目标 +8192）并验证（2）标记权重确认加载（3）若仍不行，写 aed_sync9 做同 job 整帧 b0+ROI+score 的 PC/设备逐层对照。所有修改只在 RAM / 新工作区；不写 Flash。
