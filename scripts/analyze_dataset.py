# -*- coding: utf-8 -*-
"""YOLO-OBB 数据集统计分析（v1/v2 通用）。

用法:
    .envs/det/python.exe scripts/analyze_dataset.py [数据集目录]
    默认目录: 数据集/v1

统计内容: 图片/标签配对、图片尺寸、正负 tile、类别分布、
每图框数、框宽高/面积/长宽比/角度分布、贴边(截断)框、坐标合法性、
以及 标注原始图/ 黄金层 labelme JSON 的框数核对。
"""
import json
import math
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "数据集", "v1")
GOLD_DIR = os.path.join(ROOT, "数据集", "标注原始图")
TILE = 1280  # tile 原生分辨率, 用于把归一化坐标还原成像素

data_yaml = os.path.join(DATA_DIR, "data.yaml")
names = {}
if os.path.exists(data_yaml):
    with open(data_yaml, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line[:2] in ("0:", "1:", "2:", "3:", "4:", "5:"):
                k, v = line.split(":", 1)
                names[int(k)] = v.strip()


def read_size(path):
    with Image.open(path) as im:
        return im.size  # 只读文件头, 不解码像素


def obb_geom(pts_norm):
    """8 点归一化坐标 -> (短边px, 长边px, 面积px², 长宽比, 长边角度deg[0,180))."""
    pts = np.asarray(pts_norm, dtype=np.float64).reshape(4, 2) * TILE
    d = [np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)]
    area = 0.5 * abs(sum(
        pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1]
        for i in range(4)))
    # 对边取均值配对: pair_a = 边(0-1,2-3), pair_b = 边(1-2,3-0)
    pair_a, pair_b = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    long_, short = max(pair_a, pair_b), min(pair_a, pair_b)
    e = pts[1] - pts[0] if pair_a >= pair_b else pts[2] - pts[1]
    ang = math.degrees(math.atan2(e[1], e[0])) % 180.0
    return short, long_, area, long_ / max(short, 1e-6), ang


def stats_str(vals, fmt="{:.0f}"):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return "无"
    return (f"min={fmt.format(a.min())} p25={fmt.format(np.percentile(a,25))} "
            f"中位={fmt.format(np.median(a))} p75={fmt.format(np.percentile(a,75))} "
            f"p95={fmt.format(np.percentile(a,95))} max={fmt.format(a.max())} "
            f"均值={fmt.format(a.mean())}")


print(f"数据集: {DATA_DIR}")
print(f"类别: {names}\n")

grand_cls = Counter()
grand_boxes = 0
for split in ("train", "val", "test"):
    img_dir = os.path.join(DATA_DIR, "images", split)
    lbl_dir = os.path.join(DATA_DIR, "labels", split)
    if not os.path.isdir(img_dir):
        continue
    imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    lbls = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith(".txt")}
    stem2img = {}
    for f in imgs:
        s = os.path.splitext(f)[0]
        stem2img.setdefault(s, []).append(f)
    no_lbl = [s for s in stem2img if s not in lbls]
    no_img = sorted(lbls - set(stem2img))

    sizes = Counter(read_size(os.path.join(img_dir, f)) for f in imgs)
    cls_cnt = Counter()
    boxes_per_img, neg = [], 0
    short_e, long_e, area_e, ar_e, ang_e = ([] for _ in range(5))
    border, bad_coord = 0, 0
    for f in imgs:
        lp = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
        rows = []
        if os.path.exists(lp):
            with open(lp, encoding="utf-8") as fh:
                rows = [ln.split() for ln in fh if ln.strip()]
        for r in rows:
            c = int(r[0]); pts = list(map(float, r[1:9]))
            cls_cnt[c] += 1
            if any(not (0.0 <= v <= 1.0) for v in pts):
                bad_coord += 1
            if any(v <= 0.002 or v >= 0.998 for v in pts):
                border += 1
            s, l, a, ar, ang = obb_geom(pts)
            short_e.append(s); long_e.append(l); area_e.append(a); ar_e.append(ar); ang_e.append(ang)
        if rows:
            boxes_per_img.append(len(rows))
        else:
            neg += 1
    grand_cls.update(cls_cnt)

    derived = sum(1 for f in imgs if "__r" in f)
    print(f"== {split} ==")
    print(f"图片 {len(imgs)} 张 (旋转派生 {derived}), 标签文件 {len(lbls)} 个, "
          f"缺标签图 {len(no_lbl)}, 无图标签 {len(no_img)}"
          + (f": {no_img[:5]}" if no_img else ""))
    print(f"图片尺寸: {dict(sizes)}")
    print(f"含框 tile {len(boxes_per_img)} / 负 tile {neg} (负样本占比 "
          f"{neg/len(imgs)*100:.0f}%)")
    print(f"框总数 {sum(cls_cnt.values())}, 类别分布 "
          f"{ {names.get(c, c): n for c, n in sorted(cls_cnt.items())} }")
    tot = sum(cls_cnt.values()) or 1
    print("  占比: " + ", ".join(
        f"{names.get(c, c)} {n/tot*100:.1f}%" for c, n in sorted(cls_cnt.items())))
    if boxes_per_img:
        print(f"每含框图框数: {stats_str(boxes_per_img)}")
    if short_e:
        print(f"框短边 px:   {stats_str(short_e)}")
        print(f"框长边 px:   {stats_str(long_e)}")
        print(f"框面积 px²: {stats_str(area_e)}")
        print(f"长宽比:      {stats_str(ar_e, '{:.2f}')}")
        print(f"长边角度:    {stats_str(ang_e, '{:.1f}')}")
        hist, edges = np.histogram(ang_e, bins=6, range=(0, 180))
        print("  角度直方(30°bin): " + ", ".join(
            f"{edges[i]:.0f}-{edges[i+1]:.0f}°:{hist[i]}" for i in range(6) if hist[i]))
        print(f"贴边框(坐标≈0/1, 截断产物) {border} 个, 坐标越界 {bad_coord} 个")
    grand_boxes += sum(cls_cnt.values())
    print()

print(f"三 split 合计: 图片 "
      f"{sum(len(os.listdir(os.path.join(DATA_DIR,'images',s))) for s in ('train','val','test') if os.path.isdir(os.path.join(DATA_DIR,'images',s)))}"
      f", 框 {grand_boxes} 个, 类别合计 "
      f"{ {names.get(c, c): n for c, n in sorted(grand_cls.items())} }")

if os.path.isdir(GOLD_DIR):
    g_cls, g_pages = Counter(), 0
    for f in sorted(os.listdir(GOLD_DIR)):
        if not f.endswith(".json"):
            continue
        with open(os.path.join(GOLD_DIR, f), encoding="utf-8") as fh:
            d = json.load(fh)
        g_pages += 1
        for sh in d.get("shapes", []):
            g_cls[sh.get("label", "?")] += 1
    print(f"\n黄金层(标注原始图): {g_pages} 个页面 JSON, 框 {sum(g_cls.values())} 个: "
          f"{dict(g_cls)}")
