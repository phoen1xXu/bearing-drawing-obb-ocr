"""把数据集某 split 里的 tile 画出标注框，供人工核对（尺度档对比预览用）。

用法（.envs/det 环境）：
  默认 v4 训练集，每个尺度档挑框最多的 2 张：
      .envs\\det\\python.exe scripts\\preview_annotated_tiles.py
  指定版本 / 档位 / 每档张数：
      ... --name v4 --split train --tiers native,s50,s25,full --per-tier 2
  只看某一页（页名前缀匹配）：
      ... --pages 23196-BEA-XL-K-MB1_p02

说明：
- 只画基础 tile（不含 __r 旋转 / __cp 贴图 / __dg 退化派生），标签取同目录同名 .txt
- 标签为 YOLO-OBB 四角点归一化格式：cls x1 y1 ... x4 y4
- 输出到 训练输出/<name>标注预览/，文件名 = 原tile名 + __预览.png
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# 7 类固定配色（BGR），与 data.yaml names 顺序一致
COLORS = [
    (0, 200, 255),    # 框格   橙黄
    (60, 220, 60),    # 框格1  绿
    (255, 80, 80),    # 框格2  蓝
    (80, 80, 255),    # 框格3  红
    (255, 0, 200),    # 框格4  玫红
    (0, 255, 255),    # 框格5  黄
    (255, 255, 0),    # 框格6  青
]


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    cv2.imencode(Path(path).suffix, img)[1].tofile(str(path))


def load_font(size: int = 26):
    from PIL import ImageFont
    for fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return None


def parse_args():
    p = argparse.ArgumentParser(description="渲染带标注框的 tile 预览图")
    p.add_argument("--name", default="v4")
    p.add_argument("--split", default="train")
    p.add_argument("--tiers", default="native,s50,s25", help="逗号分隔；native=无档位标记的原生 tile")
    p.add_argument("--per-tier", type=int, default=2, help="每档挑标注框最多的前 N 张")
    p.add_argument("--pages", default="", help="页名前缀过滤，逗号分隔；空=不限")
    p.add_argument("--out", default="", help="输出目录，默认 训练输出/<name>标注预览")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = ROOT / "数据集" / args.name
    img_dir = ds / "images" / args.split
    lbl_dir = ds / "labels" / args.split
    names = {}
    for line in (ds / "data.yaml").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s[:2].isdigit() and ":" in s:
            k, v = s.split(":", 1)
            names[int(k)] = v.strip()
    assert img_dir.is_dir() and lbl_dir.is_dir(), f"找不到 {img_dir} 或 {lbl_dir}"

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    pages = [p for p in args.pages.split(",") if p] or None

    def tier_of(stem: str) -> str:
        for part in stem.split("__")[1:]:  # family 之后的档位 token
            if part in ("s50", "s33", "s25", "full"):
                return part
        return "native"

    def base_only(stem: str) -> bool:
        return not any(stem.endswith(s) for s in ("__r90", "__r180", "__r270")) \
            and "__cp" not in stem and "__dg" not in stem

    out_dir = ROOT / args.out if args.out else ROOT / "训练输出" / f"{args.name}标注预览"
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for tier in tiers:
        cands = []
        for lf in sorted(lbl_dir.glob("*.txt")):
            stem = lf.stem
            if not base_only(stem) or tier_of(stem) != tier:
                continue
            if pages and not any(stem.startswith(p) for p in pages):
                continue
            lines = [l for l in lf.read_text(encoding="utf-8").splitlines() if l.strip()]
            if lines:
                cands.append((len(lines), stem))
        cands.sort(reverse=True)
        if not cands:
            print(f"[{tier}] 无基础正样本 tile，跳过")
            continue
        for n_box, stem in cands[:args.per_tier]:
            img = imread_unicode(img_dir / f"{stem}.png")
            assert img is not None, f"读图失败：{stem}"
            for line in (lbl_dir / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
                v = line.split()
                cls = int(v[0])
                pts = np.array(v[1:9], dtype=np.float32).reshape(4, 2) * [img.shape[1], img.shape[0]]
                pts = pts.astype(np.int32)
                color = COLORS[cls % len(COLORS)]
                overlay = img.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
                cv2.polylines(img, [pts], True, color, 3, cv2.LINE_AA)
                x, y = pts[:, 0].min(), pts[:, 1].min()
                cv2.rectangle(img, (x - 1, y - 30), (x + 88, y - 2), (30, 30, 30), -1)
                cv2.putText(img, f"c{cls}", (x + 3, y - 7), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 2, cv2.LINE_AA)
            # 左上角水印：档位 + 框数（中文用 PIL 叠加）
            pil_bar = None
            try:
                from PIL import Image, ImageDraw
                pil_bar = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                d = ImageDraw.Draw(pil_bar)
                tname = {"native": "原大小 native", "s50": "1/2 s50", "s33": "1/3 s33",
                         "s25": "1/4 s25", "full": "整页 full"}.get(tier, tier)
                d.rectangle([0, 0, 560, 40], fill=(20, 20, 20))
                d.text((10, 6), f"{tname} ｜ {n_box} 框", fill=(255, 255, 255),
                       font=load_font(28))
                img = cv2.cvtColor(np.array(pil_bar), cv2.COLOR_RGB2BGR)
            except Exception:
                pass
            dst = out_dir / f"{stem}__预览.png"
            imwrite_unicode(dst, img)
            print(f"[{tier}] {stem}（{n_box} 框）→ {dst.relative_to(ROOT)}")
            total += 1
    print(f"\n共渲染 {total} 张 → {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
