"""把一个目录里的预览图拼成一张大图（简易 contact sheet）。

用法（.envs/det 环境）：
  .envs\\det\\python.exe scripts\\make_contact_sheet.py --dir 训练输出\\v4标注预览 --cols 2
  ... --out 训练输出\\v4标注预览\\拼图.png --gap 12 --scale 0.5

排序规则：文件名里的尺度档 token 按档位升序（native→s50→s33→s25→full），
其余按文件名字典序；每行 cols 张，不足的行留白。
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TIER_ORDER = {"native": 0, "s50": 1, "s33": 2, "s25": 3, "full": 4}


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    cv2.imencode(Path(path).suffix, img)[1].tofile(str(path))


def sort_key(p: Path):
    tier_rank = 0  # 无档位 token = native
    for part in p.stem.split("__"):
        if part in TIER_ORDER:
            tier_rank = TIER_ORDER[part]
            break
    return (tier_rank, p.name)


def main() -> None:
    ap = argparse.ArgumentParser(description="目录内 PNG/JPG 拼成一张网格大图")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--gap", type=int, default=12, help="格间距（像素）")
    ap.add_argument("--scale", type=float, default=1.0, help="每张图先缩放再拼接，如 0.5")
    args = ap.parse_args()

    src = ROOT / args.dir if not Path(args.dir).is_absolute() else Path(args.dir)
    files = sorted([p for p in src.glob("*.png") if "拼图" not in p.name]
                   + list(src.glob("*.jpg")), key=sort_key)
    assert files, f"{src} 下没有图片"
    out = Path(args.out) if args.out else src / "拼图.png"

    tiles = []
    for p in files:
        img = imread_unicode(p)
        assert img is not None, f"读图失败：{p}"
        if args.scale != 1.0:
            img = cv2.resize(img, None, fx=args.scale, fy=args.scale,
                             interpolation=cv2.INTER_AREA)
        tiles.append(img)
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    rows = (len(tiles) + args.cols - 1) // args.cols
    canvas = np.full((rows * h + (rows - 1) * args.gap,
                      args.cols * w + (args.cols - 1) * args.gap, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, args.cols)
        y = r * (h + args.gap)
        x = c * (w + args.gap)
        canvas[y:y + t.shape[0], x:x + t.shape[1]] = t
    imwrite_unicode(out, canvas)
    print(f"{len(tiles)} 张 → {rows} 行 × {args.cols} 列 ｜ {canvas.shape[1]}×{canvas.shape[0]}"
          f" → {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    sys.exit(main())
