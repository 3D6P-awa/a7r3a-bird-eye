#!/usr/bin/env python3
"""Build R3 annotation pack (R2 17 + 19 additional A7R3A bird JPGs; 36 total).

Reads source JPGs read-only and writes only under the R3 workspace. No labels
are created: this only prepares previews/template/HTML for human annotation.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import re
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(r"E:\Agent")
R2 = ROOT / "backbone_work" / "bird_eye_train_r2_20261229"
R3 = ROOT / "backbone_work" / "bird_eye_train_r4_20261230"
PACK = R3 / "work" / "annotation_pack_r3"
PREVIEWS = PACK / "previews"
TEMPLATE = R3 / "dataset" / "a7r3a_annotation_template_r3.csv"
MAX_SIDE = 1600
SOURCE_DIRS = [
    ROOT.parent / "A7R3A" / "2026.12.6 鸟 JPG",
    ROOT.parent / "A7R3A" / "2026.11.15 JPG 鸟",
]


def main() -> int:
    (PACK / "previews").mkdir(parents=True, exist_ok=True)
    items, rows = [], []
    seen_names = set()
    for src_dir in SOURCE_DIRS:
        if not src_dir.is_dir():
            continue
        for p in sorted(x for x in src_dir.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png")):
            name = p.name
            if name in seen_names:
                name = f"{src_dir.name}__{p.name}"
            seen_names.add(name)
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                W, H = im.size
                scale = min(1.0, MAX_SIDE / max(W, H))
                pw, ph = int(round(W * scale)), int(round(H * scale))
                prev = im.resize((pw, ph), Image.Resampling.LANCZOS)
                rel = f"previews/{Path(name).stem}.jpg"
                prev.save(PACK / rel, quality=88)
            items.append({
                "name": name, "path": str(p), "preview": rel, "width": W, "height": H,
                "preview_width": pw, "preview_height": ph, "scale": scale,
                "source_dir": src_dir.name,
            })
            rows.append({
                "image": str(p), "width": W, "height": H, "preview": rel,
                "p1_x": "", "p1_y": "", "p2_x": "", "p2_y": "", "p3_x": "", "p3_y": "",
                "eye_count": "", "visible_side": "", "label_quality": "", "reviewer": "", "notes": "",
            })
    with TEMPLATE.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (PACK / "images.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    # Reuse the R2 HTML layout (read-only) and swap embedded items/storage/schema keys.
    html = (R2 / "work" / "annotation_pack" / "index.html").read_text(encoding="utf-8")
    # Use a function replacement so backslashes in Windows paths are not
    # interpreted as regex replacement escapes (which would corrupt JSON).
    html = re.sub(r"const ITEMS = .*?;\nlet idx",
                  lambda _m: "const ITEMS = " + json.dumps(items, ensure_ascii=False) + ";\nlet idx",
                  html, count=1, flags=re.S)
    html = html.replace("a7r3a_r2_annotation", "a7r3a_r3_annotation")
    html = html.replace("a7r3a_bird_annotation_r2_v1", "a7r3a_bird_annotation_r3_v1")
    html = html.replace("a7r3a_annotations_r2", "a7r3a_annotations_r3")
    html = html.replace("P4", "R3")
    (PACK / "index.html").write_text(html, encoding="utf-8")
    workflow = f"""# A7R3A 同域鸟图标注流程 R3（2026-12-29）

状态：`PREPARED_NO_HUMAN_LABELS`（只读源图，未生成任何标签；标注前不进入训练/选模）。

## 输入

- R2 原 17 张：`{SOURCE_DIRS[0]}`（预览由 R3 重新生成，R2 原包不变）
- R3 新增 19 张：`{SOURCE_DIRS[1]}`
- 合计：**{len(items)} 张 JPG**，预览长边 ≤ {MAX_SIDE} px。

## 标注

1. 打开 `{PACK / 'index.html'}`（Edge/Chrome 离线）。
2. 点击顺序：**P1 画面左眼 → P2 画面右眼 → P3 喙基部/鼻（假设；不确定可留空并备注）**。
3. 单眼图：只点可见眼，设置“可见眼数=1”并选择可见侧；若再加 P3，请把喙点作为第二个点（JSON 解析按 pts[0]=可见眼、pts[1]=P3 处理）。
4. 导出 JSON 与 CSV 到 R3 `dataset`：
   - `dataset\\a7r3a_annotations_r3.json`（主格式）
   - `dataset\\a7r3a_annotations_r3.csv`（备份）
5. 精度建议 ±1 px、双人复核；P1=画面左（x 更小）、P2=画面右（x 更大）。

## 转换与训练接入

```powershell
& 'E:\\Agent\\af-train-env\\Scripts\\python.exe' -B '{R3 / 'scripts' / 'r3_annotations.py'}' --input '{R3 / 'dataset' / 'a7r3a_annotations_r3.json'}'
```

脚本写出 `dataset\\a7r3a_annotations_manifest.csv`、`same_domain_train.csv`、`same_domain_val.csv`；随后训练加：

```powershell
--same-domain-file dataset\\same_domain_train.csv --same-domain-prob 0.5
```

同域 val 用 `r3_same_domain_eval.py` 单独报告，不混入 CUB val 主指标。建议最终按拍摄场景分组留出；36 张仅适合 pipeline 验证，建议扩到 100–300 张后再作为最终同域结论。
"""
    (R3 / "reports" / "annotation_workflow_r3.md").write_text(workflow, encoding="utf-8")
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "PREPARED_NO_HUMAN_LABELS",
        "n_images": len(items), "source_dirs": [str(d) for d in SOURCE_DIRS],
        "counts_by_dir": {d.name: sum(it["source_dir"] == d.name for it in items) for d in SOURCE_DIRS},
        "pack": str(PACK / "index.html"), "template": str(TEMPLATE),
    }
    (R3 / "reports" / "annotation_pack_r3_status.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
