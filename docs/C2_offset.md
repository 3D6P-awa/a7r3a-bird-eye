# Peregrine P2 · C2_offset | A7R3A 鸟眼 AF 实验候选

**游隼系列**沿用原发布文件和校验值。本文的 `C2_offset` 对应 **Peregrine P2**，对照基线 `C1 full ep12` 对应 **Peregrine P1**。

**Peregrine P2** is the series name for `C2_offset`. The `C1 full ep12` baseline is **Peregrine P1**. All original files and checksums are unchanged.

[预发布 / Pre-release](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/tag/v0.2-c2-offset) · [BIN](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset.bin) · [PyTorch](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset.pt) · [INT16 NPZ](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset_weights_int16.npz) · [SHA-256](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/SHA256SUMS-v0.2-c2-offset.txt)

**实机试用暂未感到明显改善。** 在一台 Sony ILCE-7RM3A 上完成了 RAM 临时挂载，挂载前核对了原厂文件，挂载后从模型路径读到的摘要与 C2 一致。此次未安装采集模块，未确认 AF 引擎是否重新读取了权重，也未做同场景盲测。C1 full ep12 仍是对照基线。现有 C1 工具没有 C2 选项，选择 C1 仍会使用旧模型。

## 哪些取景变化受益

C2_offset 从 C1 full ep12 继续量化感知训练。训练池含 59,856 张图片，来源为 CUB、NABirds 和 Birdsnap。后续针对偏心和双眼构图微调，共使用 359,887 个窗口。模型仍采用 Stage74 的 64 × 64 输入，未改动相机候选框搜索、跟踪逻辑或阈值。

锁定候选后，从 NABirds 测试划分抽取 2,443 张图片，共 2,574 个眼点。按标注模拟含眼裁剪。指定眼点的定位误差不超过 3 格且得分达到阈值才计为命中。默认阈值为 0.4928，高阈值为 0.8。

| 离线指标 / Offline metric | C1 full ep12 | C2_offset |
|---|---:|---:|
| 常规命中 / Eye hits | 1,305 / 2,574 (50.70%) | 1,477 / 2,574 (57.38%) |
| 高阈值命中 / High threshold | 46.97% | 53.11% |
| 窄裁剪 / Tight crop | 45.17% | 53.04% |
| 偏心 20 格 / 20-cell offset | 18.38% | 26.53% |
| 翅羽和身体误触发 / Wing and body triggers | 264 / 2,425 | 216 / 2,425 |
| 背景和画外误触发 / Background and out-of-frame triggers | 187 / 3,000 | 184 / 3,000 |

窄裁剪统计 2,568 个眼点。偏心测试固定 2,307 张单眼图的尺度并平移取景。两组都复用常规测试图片。常规命中提高 6.68 个百分点，按类别配对重采样的 95% 区间为 +5.20 至 +8.19 个百分点。背景误触发变化很小。另在三帧历史相机画面中，远离眼点的窗口触发从 27 增至 34 次，共 5,180 窗。仍需观察误锁和丢框。

## How to interpret the results

The first hands-on trial showed no clear change in autofocus behavior. The camera exposed the correct C2 file in RAM, but the trial did not verify that the AF engine consumed the new weights. C1 remains the comparison baseline. The existing C1 selector still loads C1.

The test starts with a crop containing an annotated eye. A hit requires the designated output to be within three grid cells and the score to reach 0.4928 or 0.8. C2 gained 172 hits at the lower threshold. This test excludes full-frame candidate selection, lens focus and continuous tracking. False triggers away from the eye rose from 27 to 34 across 5,180 windows in three historical camera frames. More controlled camera comparisons are needed.

## 文件与校验 / Artifacts

- `.bin` 为原生模型候选，共 1,080,708 字节。SHA-256 为 `931fb7cd99ed2439539943ecea7be54bfa950b070e179bc796f657bd9e0977a7`。
- `.pt` 为后续训练用检查点。公开版将本机路径改为仓库相对路径，78 个参数张量逐值一致。`epoch=7` 指首阶段起点，`refinement.epoch=4` 指最终微调轮次。
- `.npz` contains all 95 INT16 records. The [writable key list](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset_writable_keys.json) identifies 78 records. The [manifest](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset_manifest.json) contains evaluation counts and file hashes. The [verification report](https://github.com/3D6P-awa/a7r3a-bird-eye/releases/download/v0.2-c2-offset/bird_eye_stage74_c2_offset_verify.json) covers the offline export and 18,982 replay windows.
- 模型按仓库[许可](../LICENSE)仅供非商业研究。请阅读[风险说明](../DISCLAIMER.md)。For non-commercial research only.
