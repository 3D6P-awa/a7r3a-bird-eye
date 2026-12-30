# A7R3A 鸟眼 C1 部署与测试指南（RAM-only，不写 Flash）

**Languages:** [English](DEPLOY.en.md) | 中文

> 适用：**Sony A7R3A（ILCE-7RM3A），固件 1.00**  
> 目的：把本仓库的 C1 候选在相机 **RAM** 中临时生效（bind 覆盖 `/usr/sabin/sa_aed.bin`），配合 `aed_sync9` 抓取同 job 数据并验证。  
> **全程不写 Flash。** 相机重启/断电即恢复原厂。  
> C1 是研究候选（仍有 64×64 压阈值、翅羽假阳、OOB/文字误锁、ROI 覆盖与连拍掉框问题），**不是可直接交付的成品**。

> **R3（ILCE-7RM3）说明**：R3 的 `sa_aed.bin` 与 A7R3A 相同，C1 权重与模型层同样适用；**R3 上已有成功试验（社区反馈）**。不过本指南的 `av-cam` 地址、阈值、hook、`camera/` 脚本与部署流程按 A7R3A fw 1.00 编写；R3 上机请使用 R3 侧对应工具/流程，并参考 [Qiliyan-Apocalypse/a7r3-bird-eye](https://github.com/Qiliyan-Apocalypse/a7r3-bird-eye)。

---

## 0. 先读：安全红线

1. **不执行任何 Flash 擦写 / 升级 / 固件写入 / 修改分区命令。** 本流程只用 `/tmp_bt`（tmpfs）+ `mount -o bind` 覆盖文件，模块只装进 RAM。
2. **不要复用旧启动地址的 `r9_read` / `r9_rearm` 模块。** 它们把某次启动的 `aed_sync9` 静态地址写死在代码里；每次开机/重装 hook 后必须用当次 dmesg 行重新生成再编译（`c1_cam_arm.py` / `c1_cam_read.py` 会自动调用 `mk_r9_tools.py` + `build_module.py`）。历史上用旧地址模块导致内核崩溃、相机重启。
3. **`aed_sync9` 装后不可 `rmmod`**（vtable hook 留在 RAM）。结束或异常时**断电/拔电池**一次清除；相机会恢复原厂。
4. **`aed_sync8` 还在 RAM 时不要装 `aed_sync9`**（vtable 校验会拒绝）；先真正重启相机。
5. **marker 候选只用于验证“权重确实被加载”**（score 恒 ≈0.99966），不能当成品/长期使用。
6. 相机开着时不要用未知模块/旧地址模块；如遇内核崩溃、自动重启，属于“RAM 钩子/错误模块”问题——断电重启即可回到原厂（因为从未写 Flash）。
7. 电池电量充足，数据线直连电脑（不用 Hub），相机 USB 设为「大容量存储」。

> 本仓库**不包含**：Sony 固件/官方更新包、原厂 `sa_aed.bin`、服务模式工具 `deploy_ram` 及其 USB 驱动栈（在 `A7R3A-expanded-menu-1.32` 工程里）、Zig 工具链本体、训练原图。  
> 你需要自备这些本地环境（见 §1）。

---

## 1. 前置环境（一次性准备）

### 1.1 文件与目录

把本仓库克隆/解压到任意可写目录；后文用 `$r` 表示仓库根目录。脚本已按“仓库根 = C1 工作目录”解析路径（`camera/` 的上一级），并且：

> 只想下载模型 bin：可从 [v0.1-c1 Release](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.1-c1) 取 `bird_eye_stage74_c1_full_ep12.bin`，再放到仓库的 `candidates\bird_eye_stage74_c1_full_ep12.bin`。部署脚本、hook 与验证工具仍在本仓库中，直下 bin 只是不用在仓库里翻找文件。

- `candidates/`、`scripts/`、`cap_src/`、`baseline_r4b_calib/`、`work/` 都在仓库根下，脚本直接使用。
- 外部依赖位置默认沿用原工作区 `E:\Agent`，可用环境变量覆盖（在同一个 PowerShell 会话里设置）：

| 环境变量 | 含义 | 默认值 |
|---|---|---|
| `A7R3A_MENU_PROJ` | A7R3A 扩展菜单工程目录（提供 `deploy_ram.py`、`.toolchain`、`host/vendor` 中的 USB/服务模式栈） | `E:\Agent\a7r3a-research\menu-migration\vendor\src-v1.32\A7R3A-expanded-menu-1.32` |
| `A7R3A_ROOT` | 上面默认路径的基目录 | `E:\Agent` |
| `A7R3A_ZIG` | Zig 0.13 可执行文件 | `E:\Agent\a7r3a-research\tools\zig-windows-x86_64-0.13.0\zig.exe` |
| `A7R3A_PYLIB` | `pyelftools` 所在目录（仅用于构建后的可选 ELF 摘要；没有也能构建） | `E:\Agent\wb-research\pylibs` |
| `A7R3A_FACTORY_WEIGHTS` | 原厂权重目录（仅 PC 对照需要；没有时自动跳过 factory 与 C0 对照） | `E:\Agent\另一位R3开发者A协助\文件2\sa_aed_weights` |
| `A7R3A_FACTORY_BIN` | 你自行提取的原版 `sa_aed.bin` 本地副本（仅作参考/校验；本仓库不分发） | `E:\Agent\a7r3a-research\n15_extracted\sabin\sa_aed.bin` |

示例（如果不在默认位置）：

```powershell
$env:A7R3A_MENU_PROJ = 'D:\a7r3a\A7R3A-expanded-menu-1.32'
$env:A7R3A_ZIG       = 'D:\tools\zig-windows-x86_64-0.13.0\zig.exe'
$env:A7R3A_FACTORY_WEIGHTS = 'D:\a7r3a\sa_aed_weights'   # 可选
```

### 1.2 Python 环境

需要一个带 **numpy / torch / Pillow** 的 Python（原工作区用 `E:\Agent\af-train-env\Scripts\python.exe`；CPU 版 torch 也能做对照，只是慢）。

```powershell
$py = 'E:\Agent\af-train-env\Scripts\python.exe'
$r  = '<本仓库根目录>'
& $py -c "import numpy, torch, PIL; print('OK', torch.__version__)"
```

- `camera/` 脚本会 import `deploy_ram`（来自 `A7R3A_MENU_PROJ` 的 `host/` 与 `vendor/`），**这决定它能否进入服务终端、上传/读取文件**。没装好会报 `ModuleNotFoundError: deploy_ram` → 设 `A7R3A_MENU_PROJ` 或补齐工程。
- `c1_cam_arm.py` / `c1_cam_read.py` 会调用 `cap_src/mk_r9_tools.py` + `cap_src/build_module.py` 现编 ARM 模块；需要 `A7R3A_ZIG` 指向 Zig 0.13（脚本会把 Zig 缓存重定向到 `cap_src/zigcache/`，确保该目录可写；不需要管理员权限）。

### 1.3 相机状态

- A7R3A 固件 1.00；开机正常；数据线直连；USB 连接设为「大容量存储」。
- 建议先确认相机上原厂 `sa_aed.bin` 正常（MD5 `4c22de8c53b0a77f63e843bd7675f401`）。若之前测试过且未清理，**先重启相机**再从本流程开始（RAM 的 bind 与 hook 都会清掉）。
- 菜单：启用 **动物眼部 AF**（AF 模式可在 AF-S / AF-C / 驱动连拍之间切换测试）。
- 准备好测试目标：实景鸟，或相机对着显示器/平板上的**全屏鸟图**（避免浏览器箭头等 UI 干扰；用同一张图对比候选最佳）。

---

## 2. 流程总览

```
（可选）factory 基线 → setup --candidate c1 → arm → 拔 USB / 对鸟半按 AF 等数秒 / 插回
→ read --tag c1 → （换候选则重复 setup/arm/read）→ unmount → 核对 FACTORY_MD5_OK → 断电重启清 hook
```

时间参考：`setup` 数十秒；`arm` 需编译两个小模块；相机上测一次几秒；`read` 读回几 MB 数据 + PC 对照（有 GPU 时快，CPU 慢一些）。

---

## 3. 分步操作

> 下面命令均在 PowerShell 里执行；`$py`、`$r` 见 §1。若你用原工作区 `E:\Agent\backbone_work\bird_eye_train_c1_20261230` 的旧脚本，流程相同，但新克隆的仓库已做好路径适配。

### 3.1（可选）原厂基线：不挂载，只装 hook

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate factory
```

`factory` 只会卸载现有 bind/tmpfs 并装 `aed_sync9.ko`（不挂任何候选），然后核对原厂 MD5。看到 `SETUP_OK factory` 即可。  
接着（仅当你需要原厂 angle 基线时）：

```powershell
& $py "$r\camera\c1_cam_arm.py"
# ARMED_OK → 拔 USB → 相机对鸟/文字等，等几秒 → 插回 USB
& $py "$r\camera\c1_cam_read.py" --tag factory --outdir "$r\r9_capture_factory" --no-compare
```

原厂 angle 应非零（历史测得 −10.06° / −5.48° / −24.04°）。不需要基线可直接跳到 3.2。

### 3.2 挂载 C1 + 装 hook

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate c1
```

脚本会：

1. 读 `/proc/modules`：若有 `aed_sync8` → 直接报错退出（**去重启相机**）；若已有 `aed_sync9` → 跳过 insmod（hook 保留）。
2. 读 `candidates/bird_eye_stage74_c1_full_ep12.bin`，校验大小 1,080,708 B 与 MD5 `b2d8b610d93e7c69cfa83e1bd9406e3f`。
3. 挂 `/tmp_bt` tmpfs（16 MB），上传候选到 `/tmp_bt/sa_aed.bin`，核对 MD5，`chmod 644`、`chown 57285:1000`、`touch -t 202103230000`。
4. `mount -o bind /tmp_bt/sa_aed.bin /usr/sabin/sa_aed.bin`，再显示挂载后文件的 MD5（应为候选 MD5）。
5. 上传并 `insmod /tmp_bt/aed_sync9.ko`，dmesg 应出现 `aed_sync9: apply=0 ...`（含 `arm_va=... in_hits=... ring_in=... cap_param=... frame=... frame_max=...` 地址行），保存到 `r9_sync_dmesg.txt`。

**成功标志**：末尾打印 `SETUP_OK c1 ...`，且 `/proc/modules` 有 `aed_sync9`、挂载 MD5 为候选 MD5。

> 若报 `aed_sync9 did not apply` / `apply != 0`：不要继续；断电重启后重来，或检查 hook 安装环境。  
> 若报 `candidate c1 bad size/md5`：候选被改过/不完整；从仓库重新获取原文件，别改 `cam_common.py` 里的哈希来绕过。

### 3.3 arm（现场生成并装 rearm/read 模块，退出终端）

```powershell
& $py "$r\camera\c1_cam_arm.py"
```

脚本会：

1. 确认 `aed_sync9` 已加载（相机重启过就会报错 `aed_sync9 is not loaded; camera rebooted? rerun c1_cam_setup.py`）。
2. 从 `r9_sync_dmesg.txt`（或当前 dmesg 中的 `aed_sync9:` 行）解析本次启动地址，调 `mk_r9_tools.py` 生成 `r9_rearm.c` / `r9_read.c` / `meta_r9_*.S`，再用 Zig 编译。
3. 上传并 `insmod /tmp_bt/r9_rearm.ko`。**注意：`r9_rearm` 的 `init_module()` 写完 arm/cap_info 后按设计返回 −1，所以 insmod 显示错误是正常的**；看 dmesg 是否出现 `r9_rearm: arm=1 cap=0`。
4. 关闭服务终端（`terminal disabled`），打印 `ARMED_OK`。

**成功标志**：看到 `ARMED_OK` 与 `terminal disabled`。之后相机回到正常取景界面。

### 3.4 在相机上触发 AF（关键步骤）

1. **拔掉 USB**（ARMED_OK 后按提示拔）。
2. 相机对实景鸟，或对着显示器/平板的**全屏鸟图**（不要有浏览器箭头、窗口边框等干扰；用同一张图做 A/B）。
3. 确保「动物眼部 AF」开启；半按 AF 触发对焦（AF-S 或 AF-C / 驱动连拍皆可测试）。
4. **保持数秒**（`aed_sync9` 的 ring 会持续记录 IN/OUT；一次性捕获在 arm 后等到第一个 `OUT q[11] == IN p[13]` 的 job 才完成）。
5. 把 USB **插回电脑**。

> 如果第一次没触发成功（`status != OK` / `same_job_tag_match=false`），重新执行 `c1_cam_arm.py`（重新 arm），再按上面拔插+对焦一次。一般多试一次即可。

### 3.5 读回并解析（以及 PC 对照）

```powershell
& $py "$r\camera\c1_cam_read.py" --tag c1 --outdir "$r\r9_capture_c1"
```

脚本会：

1. 用保存的当次 dmesg 地址重新生成并编译 `r9_read.ko`；上传、insmod。
2. 通过 `/dev/mem` 读出 `aed_sync9` 元数据（1314 words）与整帧 b0（最多 136,320 B，按 5 个 32 KiB 块），保存为 `r9_meta.bin`、`r9_frame.bin`。
3. 运行 `scripts/r9_parse_capture.py` 写出 `capture_parsed.json`、`b0_Y.npy/png`、`roi_Y.npy/png`（若有）等。
4. 若 `status == OK` 且未加 `--no-compare`，运行 `scripts/c1_compare_capture.py`：在 PC 上用同一 b0 帧、同一 ROI 重建 64×64 输入，跑 C0 checkpoint / C1 权重 / marker 权重（若设了 `A7R3A_FACTORY_WEIGHTS` 还会加 factory），输出 `capture_compare_<tag>.json`、`layers_<model>_<tag>.npz`、`x64_<tag>.npy`。
   - 没装 `A7R3A_FACTORY_WEIGHTS` 时脚本会自动跳过 factory 与 C0 checkpoint 对照（C0 需要原厂基础权重构建模型结构；C1 与 marker 权重目录不依赖它）。
   - 完全不想跑对照（例如机器没 torch / 只取数据）：加 `--no-compare`。

**成功标志**：

- 控制台显示解析结果，`capture_parsed.json` 里：
  - `"status": "OK"`；
  - `cap_info.state == 2`、`cap_info.same_job_tag_match == true`、`in_tag == out_tag`；
  - `param.roi`（cx,cy,rw,rh,top_left_x/y）、`param.b0`（w,h,stride）；
  - `q.score`、`q.score_q16`、`q.points_px`、`q.angles_deg`、`q.tag`、`q.valid`。
- 若做 PC 对照：`capture_compare_c1.json` 中有各模型的 `score_pc` / `score_device` / `score_diff_pc_minus_device` / `point_compare[*].dist_px`。
- 已知现象（不一定是故障）：设备 `q.score` 低，可能只是这次 job 的 ROI 没盖到眼中心（C1 的 ROI 覆盖问题），**不能只用它判断权重没加载**；权重加载请用 marker 测（§3.7）。

### 3.6 换候选 / 重复测试

- 同一启动内换候选：再跑 `c1_cam_setup.py --candidate c0|marker|c1` 即可（重新 bind，hook 复用，不重复 insmod）。
- `arm` 是一次性 latch：每次重新捕获前都要再跑 `c1_cam_arm.py`（`r9_rearm` 会把 `arm` 置 1 并清 cap_info）。
- 换候选后记得重新拔插 USB + 对鸟，然后再 `read`。
- C0/marker 的哈希在 `cam_common.py` 中硬编码；不要用改过的 bin 冒充（会校验失败）。

### 3.7 marker 加载验证（推荐在怀疑“权重没加载”时做一次）

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate marker
& $py "$r\camera\c1_cam_arm.py"
# ARMED_OK → 拔 USB → 对同一鸟图半按 AF 数秒 → 插回
& $py "$r\camera\c1_cam_read.py" --tag marker --outdir "$r\r9_capture_marker"
```

**判定**：
- 设备 `q.score` ≈ **0.99966**（Q16 ≈ 65514）且 ring 多次 OUT 都是高值 → marker 确实加载，说明“挂载—加载”通路正常；
- 若 marker 仍只有 0.003–0.03 这类低分 → 未真正加载/被共享内存旧对象复用；结合 `reports/` 历史记录与切 AF 模式（动物眼部 AF 关→开）再试。

### 3.8 结束：卸载 + 核对原厂 + 断电重启

```powershell
& $py "$r\camera\c1_cam_unmount.py"
```

脚本会 `umount /usr/sabin/sa_aed.bin`、`umount /tmp_bt`，检查 `/proc/mounts` 无 `sa_aed`，核对 `/usr/sabin/sa_aed.bin` MD5。

**必须看到 `FACTORY_MD5_OK`**（原厂 MD5 `4c22de8c53b0a77f63e843bd7675f401`）。

然后**断电/拔电池重启相机**以清除 RAM 中的 `aed_sync9` hook（重启后所有 RAM 挂载与模块都消失，回到原厂）。如果只是在相机开着时 `umount`，hook 还在，**下次测试前要重启**（或按脚本 `aed_sync9 already loaded` 提示复用，但最终清理仍需重启）。

> 若 `FACTORY_MD5_BAD`：不要继续操作/写任何东西。检查挂载是否因 busy 卸载失败；直接断电重启，再次核对原厂 MD5（Flash 未被修改，重启后应恢复原厂）。

---

## 4. 成功长什么样（2026-12-30 真机记录摘要）

| 捕获 | 设备 score | PC 对照 / 差 | 三点差 P1/P2/P3 | ring | 说明 |
|---|---:|---|---|---|---|
| factory（不挂载） | 0.0 | — | — | max 0 / 0 ≥ Tlow | angle **−10.06°, −5.48°, −24.04°**（非零） |
| C0 r4b_ep02 | 0.000412 | PC 0.000428（+1.57e-5） | 0.61 / 0.34 / 0.06 px | max 0.7643 / 1 ≥ Tlow | C0 权重确实运行；高分点在画外 |
| marker | **0.9996643**（Q16 65514） | PC 0.9996645（+2.4e-7） | 对 PC C1 0.45 / 1.83 / 0.15 px | **32/32 全高值** | **加载确认** |
| C1 第一轮 320×213 | 0.0000610 | PC 0.0000600（−1.0e-6） | 0.55 / 0.53 / 0.14 px | max 0.4509 / 0 ≥ Tlow | 最近 32 ROI 未覆盖眼中心 |
| C1 第二轮 160×106 | 0.0000763 | PC 0.0000816（+5.3e-6） | 0.39 / 0.50 / 0.06 px | max 0.0107 / 0 ≥ Tlow | b0 分辨率降为 160×106 |
| C1 最终复载 320×213 | 0.0 | PC 0.0（0） | 2.27 / 2.47 / 0.0 px | max 0.8058 / 2 ≥ Tlow、1 ≥ Thigh | 出现翅部假阳与 OOB 高分 |

同帧 PC 扫描（C1 第一轮 320×213 实拍帧，眼位约 197,86.5）：C1 全局最高 0.999327（距眼 1.67 px）、含眼窗 ≥Tlow 65 个；同帧 C0 最高分点距眼 71.47 px、含眼窗 ≥Tlow 0 个。  
详见 `reports/hardware_results_summary.json`、`01_REPORT_CN.md`、`03_CURRENT_STATUS.md`。

---

## 5. 常见问题排查

| 现象 | 处理 |
|---|---|
| `ModuleNotFoundError: deploy_ram` / 找不到 USB 驱动 | `A7R3A_MENU_PROJ` 指向的工程不对或未准备扩展菜单工程；设好环境变量后重试。本仓库不包含该工程。 |
| 连不上相机 / 进不了服务终端 | 确认 A7R3A FW1.00、数据线直连、USB 大容量存储；关闭占用相机的其他程序；沿用你之前已验证的 `deploy_ram` 服务终端流程。 |
| `aed_sync8 is already loaded` | 先断电重启相机清掉旧的 `aed_sync8` hook；不要强行装 sync9。 |
| `aed_sync9 did not apply` / `apply=-...` | hook 安装失败；看脚本打印的 dmesg；断电重启后重试。不要继续执行 arm/read。 |
| `aed_sync9 is not loaded; camera rebooted?` | 相机重启过会清 RAM；重新 `c1_cam_setup.py --candidate c1`，再 `c1_cam_arm.py`。 |
| `aed_sync9 address line not found in ...r9_sync_dmesg.txt` | `r9_sync_dmesg.txt` 是旧的/空的。重新 `c1_cam_setup.py`（它会 `dmesg -c` 后 insmod 并写新 dmesg 地址行）；不要手工改地址行。 |
| `build_module failed` / 找不到 zig | 设置 `A7R3A_ZIG` 指向 Zig 0.13；确认 `cap_src/zigcache/` 可写。`pyelftools` 缺失只影响摘要打印，不影响 `.ko` 构建。 |
| `insmod r9_rearm` 报错/非零返回 | **设计如此**（模块 init 写完后返回 −1）。看 dmesg 是否有 `r9_rearm: arm=1 ...`，并确认打印了 `ARMED_OK`。 |
| `insmod r9_read` 失败 / `r9_read dmesg chunks missing` | 重新 `arm` 后再 `read`；确认没有重启过相机、`aed_sync9` 仍在 `/proc/modules`；确保 dmesg 未被其他命令清空。 |
| `capture_parsed.json` 的 `status != OK` / `same_job_tag_match=false` | arm 后一次 job 没等到匹配标签被中止。重新 `c1_cam_arm.py`，再拔 USB→对鸟→等几秒→插回；多试一次。 |
| `q.score` 很低（例如 0.000x / 0.010x） | 先看 `param.roi` 是否覆盖眼中心（用 `b0_Y.png` 对照）；C1 的 ROI 覆盖是已知问题；低分不等于权重没加载。用 marker 测试确认加载；用 PC 对照（`capture_compare_*.json`）看同一 ROI 的 PC 分。 |
| marker 测试也低 | 检查是否真的挂了 marker（setup 输出/挂载 MD5、`--candidate marker`）、相机是否在测试前重启、hook 是否还在；切「动物眼部 AF 关→开」再 arm/试一次。 |
| PC 对照报错（torch / 找不到权重） | 加 `--no-compare` 只取数据；或换带 torch 的 Python；factory 权重目录缺失时本仓库脚本会自动跳过 factory 与 C0（可选设 `A7R3A_FACTORY_WEIGHTS`）。 |
| `c1_cam_unmount.py` 输出 `FACTORY_MD5_BAD` | 检查 `/proc/mounts` 中 `sa_aed` 是否已卸载；若 umount 失败/busy，直接断电重启；重启后再次核对原厂 MD5。**不要写 Flash、不要刷机。** |
| 相机异常 / 内核崩溃 / 自动重启 | 立即断电/拔电池，等几秒再开机；RAM 挂载与 hook 全清，恢复原厂。检查是否用了旧地址模块或旧 dmesg；本仓库脚本每次都会重建 `r9_read/r9_rearm`。 |
| 装完模块后“死机/黑屏” | 断电重启即可（未写 Flash）。不要同时装多个 hook（sync8 + sync9）。 |

---

## 6. 结果文件说明

一次 `read` 之后，在 `--outdir`（默认 `r9_capture/`）下通常会得到：

| 文件 | 内容 |
|---|---|
| `r9_meta.bin` | 1314 words 元数据（cap_info、AedInputParam 14 字、OUT q[0..11]、ring_in 32×20、ring_out 32×20） |
| `r9_frame.bin` | 同 job 的 b0 整帧（按实际 stride×h；可到 136,320 B） |
| `capture_parsed.json` | 解析结果：`status`、`cap_info`、`param`（b0/b1/b2/ROI/exec_id）、`q`（score/score_q16/points_px/angles/tag）、`ring_in`、`ring_out` |
| `b0_Y.png` / `roi_Y.png` | 整帧 b0 与 ROI 的 Y 图（便于肉眼核对眼位置 / ROI 是否覆盖） |
| `x64_<tag>.npy` | 按硬件 corner-bilinear 约定送入模型的 64×64 输入 |
| `capture_compare_<tag>.json` | PC 各模型（C0/C1/marker[/factory]）对同一输入的 score、坐标、与设备输出点差 |
| `layers_<model>_<tag>.npz` | C0/C1 的逐层张量（N0–N6、f42/f60、feat_pre/se、hidden100、acc29/score） |
| `read_dmesg.txt` | 本次读取模块的 dmesg（PA/长度等） |

历史捕获的 dir 命名：`hardware_captures/r9_capture_factory/`、`r9_capture_c0/`、`r9_capture_marker/`、`r9_capture_c1/`、`r9_capture_c1b/`、`r9_capture_c1_final/`。

---

## 7. 参考

- `01_REPORT_CN.md`：C1 对照试验主报告（含 A/B/C 试验设计与逐层对拍）。
- `02_HARDWARE_RUNBOOK.md`：2026-12-30 真机 runbook（本指南的历史版本，操作等价；本文件补充了路径适配、环境变量与排错）。
- `03_CURRENT_STATUS.md`：PC 与真机结果、当前问题、C2 计划。
- `reports/hardware_results_summary.json`、`hardware_images/`、`camera_logs/`：原始记录与截图。
- `docs/已知问题与下一步.md`：C1 问题汇总与连拍假设/验证步骤。

> 再次强调：**只在 RAM 里 bind，不写 Flash；结束必须 `c1_cam_unmount.py` 看到 `FACTORY_MD5_OK`，再断电重启清 hook。**
