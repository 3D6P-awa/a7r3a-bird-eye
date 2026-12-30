# C1 真机对照试验 Runbook（RAM-only，不写 Flash）

状态：本手册已于 2026-12-30 19:31–19:45 对真实 A7R3A 执行完毕（factory → C0 → marker → C1 → C1 第二轮），结果见 `reports\hardware_results_summary.json` 与主报告 §6：
- marker 真机 score Q16=65514（0.9996643），32/32 ring OUT 高值，加载确认；
- C0/C1 同 job 的 PC-设备点差 ≤0.61 px、score 差 ≤1.6e-5；
- C1 第一轮 320×213 实拍帧离线全图扫描：含眼窗 65 个 ≥Tlow，最高 0.99933、预测点差 1.67 px（64×64 含眼窗最高 0.8056），C0 同帧含眼窗最高仅 0.0004；
- 设备 ring 最近 32 个候选未覆盖眼中心，故 C1 实机 ring max 仅 0.4509；下一步针对 ROI 搜索覆盖/保持 320×213 模式。
- bind/tmpfs 已卸载并核对原版 MD5 `4c22de8c53b0a77f63e843bd7675f401`。RAM 中的 `aed_sync9` hook 需对相机断电一次清除。

本手册保留为复现步骤；其中 `c1_cam_setup.py` 已修复 `open_camera()` 漏 `UsbDriverList.__enter__()` 的问题，并在检测到旧 `aed_sync8` 时要求先真正重启相机。

## 0. 前置

- 相机：A7R3A，正常开机、使用数据线直连、USB 连接设为「大容量存储」；首次需按既有流程进入 service terminal。
- 一律不写 Flash：候选只经 `tmpfs /tmp_bt` → `mount -o bind /tmp_bt/sa_aed.bin /usr/sabin/sa_aed.bin` 覆盖；退出终端后按需拔 USB 触发正常 AF。
- `aed_sync9.ko` 安装后**不可 rmmod**（hook 留在 RAM，重启自动清除）。切候选时只重挂 bind，不重复 insmod（脚本会检测已加载并跳过）。
- 每次相机重启都会清除 RAM 挂载与 hook；重新从 `c1_cam_setup.py` 开始。

工作区：`E:\Agent\backbone_work\bird_eye_train_c1_20261230`  
Python：`E:\Agent\af-train-env\Scripts\python.exe`

## 1. 试验 B 前置：原厂（不挂载）ring 角度基线

```powershell
$py='E:\Agent\af-train-env\Scripts\python.exe'
$r='E:\Agent\backbone_work\bird_eye_train_c1_20261230'
& $py "$r\camera\c1_cam_setup.py" --candidate factory
```

`c1_cam_setup.py` 只装 `aed_sync9.ko`，不挂载任何候选；`factory` 下 `/usr/sabin/sa_aed.bin` 应为原版 MD5 `4c22de8c53b0a77f63e843bd7675f401`。

```powershell
& $py "$r\camera\c1_cam_arm.py"
```

出现 `ARMED_OK` 后：按提示拔 USB，让相机正常运行若干秒（对文字/鸟图均可），再插回 USB，然后读：

```powershell
& $py "$r\camera\c1_cam_read.py" --tag factory --no-compare
```

读 `r9_capture\capture_parsed.json` 的 `q.angles_deg` 与 `ring_out[*].angles_deg`；记录原厂 angle 是否非 0。`aed_sync9` 记录 ring 不受 capture 是否完成影响。

## 2. 试验 A/B 主流程（同一启动内依次切 C0 → marker → C1）

每次换候选后都重新 `arm → 拔 USB → 同一鸟图全屏 → 等数秒 → 插回 → read`。

### 2.1 C0（r4b_ep02，中心=0 约定）

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate c0
& $py "$r\camera\c1_cam_arm.py"
```

等 `ARMED_OK` 后：拔 USB → 对鸟图全屏（记录是否只剩鸟、无浏览器箭头）→ 等数秒 → 插回 → 

```powershell
& $py "$r\camera\c1_cam_read.py" --tag c0
```

结果在 `r9_capture\capture_compare_c0.json`，同时看到 `capture_parsed.json` 的 `q`。  
C0 的 raw 坐标在设备公式下应从窗口中心整体偏半窗；设备 score 若仍全 < 0.4928 属预期待验证项。

### 2.2 标记权重（`score≈0.9996645`）

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate marker
& $py "$r\camera\c1_cam_arm.py"
```

若需要试验 B 变体：可在 `ARMED_OK` 后按以下顺序各做一次 `arm → 读`（或保持当前捕获）：
1. 不切 AF，直接读一次；
2. 菜单切「动物眼部 AF 关→开」，再 arm、读一次；
3. 切人眼/动物眼模式，再 arm、读一次；
4. 最后再 `arm → 拔 USB → 插回 → read`。

```powershell
& $py "$r\camera\c1_cam_read.py" --tag marker
```

判定：
- 若设备 `q.score` 为 ≈0.9997（或 Q16≈65514±少量 LSB），说明标记候选确实被加载；
- 若仍报低分（历史低分约 0.003–0.03），说明未加载/共享内存旧对象复用，需要继续用切模式/reload 触发点确认；
- `q.points_px` 可同时看是否落在合理位置。

### 2.3 C1（`raw=u*16384` 修正候选）

```powershell
& $py "$r\camera\c1_cam_setup.py" --candidate c1
& $py "$r\camera\c1_cam_arm.py"
```

同 2.1 的拔插/鸟图操作后：

```powershell
& $py "$r\camera\c1_cam_read.py" --tag c1
```

结果在 `r9_capture\capture_compare_c1.json`：
- `q.score` 若 ≥0.4928，观察 `q.points_px` 是否落在鸟眼上（可以用 `r9_capture\b0_Y.png` 和 `roi_Y.png` 对照）；
- 若仍全 <Tlow，比对 `C1_full_ep12` 的 `score_pc` 与 `score_device` 是否一致；
- C0 `pred_px_device_formula` 应显示半窗偏移；C1 应接近设备 `points_px`。

## 3. 试验 C：同 job 整帧 b0 + ROI + OUT 逐层对照

`aed_sync9` 已在每次 `c1_cam_read.py` 自动完成：
1. `g_cap_param[14]` = 同 job AedInputParam（b0/b1/b2 pa/stride/dims + ROI + p13 标签）；
2. `g_frame_b0[136320]` = 同 job b0 **整帧**（320×213 或 160×106 按自身 stride 全行拷贝，不截窗口）；
3. `g_cap_q[12]` = 同 job OUT q[0..11]；
4. 仅当 OUT `q[11] == IN p[13]` 时才标记 `state=2`，`r9_capture\capture_parsed.json` 记录 `in_seq/out_seq/in_tag/out_tag/same_job_tag_match=true`；
5. `r9_read.ko` 用 5 个 32 KiB kmalloc chunk + 1 个 metadata chunk 暴露 PA，用户态 `dd if=/dev/mem` 读出，经 `r9_parse_capture.py` 还原整帧 Y、ROI 64×64；
6. `c1_compare_capture.py` 用设备公式逐层计算 C0/C1/marker/factory 的 PC 结果，并写出 `layers_C1_full_ep12_<tag>.npz`（N0–N6、f42/f60、feat_pre/feat_se、hidden100、score_acc29、score）。

若 `capture_parsed.json` 的 `status != OK`：多半是 arm 后首个 IN 被中止/标签不匹配，重新 `c1_cam_arm.py` + 拔插操作即可，不用重装模块。

## 4. 结束清理

```powershell
& $py "$r\camera\c1_cam_unmount.py"
```

确认输出 `FACTORY_MD5_OK`，`/proc/mounts` 无 `sa_aed`。此时 hook 仍在 RAM；**断电重启相机**后才完全回到原版。

## 5. 硬边界

- 不执行任何 Flash 擦写/升级/固件写入命令。
- 不使用旧 boot 地址：`mk_r9_tools.py` 每次从本轮 `aed_sync9:` dmesg 行重新生成 rearm/read 模块地址并重编。
- `aed_sync8` 仍在 RAM 时不要装 `aed_sync9`（vtable 校验会拒绝）；需要先重启相机。
