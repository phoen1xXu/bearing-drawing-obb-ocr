"""第二步：构建训练数据集——按张划分 + 原生 tile 切片派生 + 90° 旋转派生 + YOLO-OBB 转换。

用法：E:\\ClaudeFlies\\yoloOBB_OCR_qwenvl\\.envs\\det\\python.exe scripts\\step2_build_dataset.py --name v2
      （数据集名必须显式指定，防误覆盖已有版本；目录已存在时须加 --force 才允许重建）

输入：数据集/标注黄金层/（第一步产物）+ 数据集/标注原始图/*.png + 标注原始图/labels.txt
输出：数据集/<name>/
      images/{train,val,test}/  labels/{train,val,test}/   data.yaml
      split.json / build_config.json / 质检样例/
      数据集/<name>构建报告.md

关键约定（§3.7）：
- 训练单元 = 原生分辨率 tile，与推理切片同参数（1280、20% 重叠）；禁止整图缩小样本入训练
- 按「张」划分 7:2:1，val/test 只放原生真实 tile，不含任何派生变体
- 旋转派生（90/180/270）仅进 train、仅旋转让框的（正）tile；负 tile 不旋（无新信息）
- 框被切边：可见面积比 >= VIS_MIN 才归属该 tile，几何取截交多边形的最小外接矩形
- 无框 tile（标题栏/参数表等）保留作背景负样本，空 txt
- 类别：以 labels.txt 行序为 id；在黄金层没有框的类别不纳入数据集
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_IMG = ROOT / "数据集" / "标注原始图"
SRC_GOLD = ROOT / "数据集" / "标注黄金层"

NAMES: dict[int, str] = {}            # main() 里按黄金层实际出现的类别填充
CLASSES_COLOR: dict[int, tuple] = {}  # 同上，按调色板取色
DST: Path = None                      # 同上，= 数据集/<name>/
REPORT: Path = None                   # 同上，= 数据集/<name>构建报告.md

TILE = 1280
STRIDE = 1024          # 重叠 256px = 20%，与推理切片同参数
VIS_MIN = 0.65         # 框可见面积比低于此不归属该 tile
MIN_SIDE = 2.0         # 截交后最小外接矩形短边低于此丢弃
ROTATIONS = (90, 180, 270)
PALETTE = [(0, 0, 255), (0, 180, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255),
           (255, 255, 0), (128, 128, 128)]  # BGR；前 3 色与 v1 一致
COLOR_NAMES = ["红", "绿", "蓝", "黄", "紫", "青", "灰"]
NO_LABEL_PAGE = "F-581621.02.TR2_N1_p01"  # 无标注计算表页（已目检确认），整页负样本

# 确定性手工划分（35 张 = 24/7/4），沿自 v1 保证各版本 test 可比，理由见 v1构建报告.md
SPLITS = {
    "train": [
        "23196-BEA-XL-K-MB1_p02", "23196-BEA-XL-K-MB1_p04",
        NO_LABEL_PAGE,
        "F-581621.02.TR2_N1_p02", "F-581621.02.TR2_N1_p03", "F-581621.02.TR2_N1_p04",
        "F-581621.02.TR2_N1_p06", "F-581621.02.TR2_N1_p07", "F-581621.02.TR2_N1_p08",
        "F-581621.02.TR2_N1_p09", "F-581621.02.TR2_N1_p11", "F-581621.02.TR2_N1_p13",
        "F-581621.02.TR2_N1_p14", "F-581621.02.TR2_N1_p16",
        "NJ1068-M1-C3_N1_p01", "NJ1068-M1-C3_N1_p03", "NJ1068-M1-C3_N1_p04",
        "NJ1068-M1-C3_N1_p05", "NJ1068-M1-C3_N1_p07", "NJ1068-M1-C3_N1_p08",
        "NJ1068-M1-C3_N1_p09", "NJ1068-M1-C3_N1_p11", "NJ1068-M1-C3_N1_p12",
        "Z-512389-3005-BIU.IR.T_C5_EDS_006_00_p01",
    ],
    "val": [
        "23196-BEA-XL-K-MB1_p01",
        "F-581621.02.TR2_N1_p05", "F-581621.02.TR2_N1_p10", "F-581621.02.TR2_N1_p15",
        "NJ1068-M1-C3_N1_p02", "NJ1068-M1-C3_N1_p10",
        "Z-512389-3005-BIU.AU.T_C5_EDS_006_00_p01",
    ],
    "test": [
        "23196-BEA-XL-K-MB1_p03",
        "EDS_IR_31324-X-WA-3002_000_00_3859_p01",
        "F-581621.02.TR2_N1_p12",
        "NJ1068-M1-C3_N1_p06",
    ],
}

QC_EVERY_SPLIT = 2  # 每 split 叠加框渲染的正/负 tile 各取几张


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    ok, buf = cv2.imencode(path.suffix, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if ok:
        buf.tofile(str(path))


def tile_origins(size: int) -> list[int]:
    n = max(1, math.ceil((size - TILE) / STRIDE) + 1)
    return sorted({int(round(v)) for v in np.linspace(0, size - TILE, n)})


def load_golden() -> dict:
    """{stem: (W, H, [(label_str, corners(4,2) float32)])}，读黄金层 JSON。"""
    out = {}
    for jf in sorted(SRC_GOLD.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        boxes = [(s["label"], np.asarray(s["points"], dtype=np.float32)) for s in d["shapes"]]
        out[jf.stem] = (d["imageWidth"], d["imageHeight"], boxes)
    return out


def build_names(present: set[str]) -> dict[int, str]:
    """labels.txt 行序为准，只保留黄金层里真有框的类别；异常情况直接报错退出。"""
    all_labels = [ln.strip() for ln in (SRC_IMG / "labels.txt").read_text(encoding="utf-8").splitlines()
                  if ln.strip()]
    unknown = sorted(present - set(all_labels))
    if unknown:
        sys.exit(f"黄金层出现 labels.txt 之外的类别 {unknown}，请先回标注工具改正或更新 labels.txt 后重跑")
    kept = [n for n in all_labels if n in present]
    empty = [n for n in all_labels if n not in present]
    print(f"[类别] 纳入 {len(kept)} 类（labels.txt 行序）: {kept}"
          + (f"；定义了但无标注、不纳入: {empty}" if empty else ""))
    return dict(enumerate(kept))


def clip_boxes_to_tile(boxes, x0: float, y0: float):
    """-> ([(cid, tile局部四角)], 截断计数, 丢弃计数)。"""
    kept, n_clip, n_drop = [], 0, 0
    tile_poly = np.array([[x0, y0], [x0 + TILE, y0], [x0 + TILE, y0 + TILE], [x0, y0 + TILE]],
                         dtype=np.float32)
    for cid, corners in boxes:
        area = float(cv2.contourArea(corners))
        if area <= 0:
            n_drop += 1
            continue
        inter, ipoly = cv2.intersectConvexConvex(corners.astype(np.float32), tile_poly)
        if inter <= 1e-6 or ipoly is None or len(ipoly) < 3:
            continue  # 与该 tile 不相交，不算丢弃
        if inter / area < VIS_MIN:
            n_drop += 1
            continue
        if inter / area < 1.0 - 1e-3:
            n_clip += 1
        (cx, cy), (w, h), ang = cv2.minAreaRect(ipoly.astype(np.float32))
        if min(w, h) < MIN_SIDE:
            n_drop += 1
            continue
        local = cv2.boxPoints(((cx, cy), (w, h), ang)) - [x0, y0]
        np.clip(local, 0.0, float(TILE), out=local)
        kept.append((cid, local))
    return kept, n_clip, n_drop


def rotate_points(corners: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    """tile 内四角随 np.rot90(img, k) 的精确坐标映射（k=1 即 90°）。"""
    pts = corners.copy()
    for _ in range(k):
        x = pts[:, 0].copy()
        pts[:, 0] = pts[:, 1]
        pts[:, 1] = float(w) - x
        w, h = h, w
    return pts


def write_label(path: Path, items, w: int = TILE, h: int = TILE) -> None:
    lines = []
    for cid, c in items:
        vals = np.clip(c.flatten() / np.array([w, h] * 4, dtype=np.float64), 0.0, 1.0)
        lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in vals))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def render_qc_one(crop, items):
    vis = crop.copy()
    for cid, c in items:
        cv2.polylines(vis, [np.round(c).astype(int)], True, CLASSES_COLOR[cid], 3)
        cv2.putText(vis, NAMES[cid], tuple(np.round(c[0]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, CLASSES_COLOR[cid], 3)
    return vis


def main() -> None:
    global NAMES, CLASSES_COLOR, DST, REPORT
    ap = argparse.ArgumentParser(description="按黄金层标注构建 YOLO-OBB 切片数据集")
    ap.add_argument("--name", required=True, help="数据集名（如 v2），输出到 数据集/<name>/")
    ap.add_argument("--force", action="store_true", help="输出目录已存在时允许覆盖重建")
    args = ap.parse_args()

    DST = ROOT / "数据集" / args.name
    REPORT = ROOT / "数据集" / f"{args.name}构建报告.md"
    if DST.exists() and not args.force:
        sys.exit(f"数据集/{args.name} 已存在；确要重建请加 --force（覆盖同名文件，不删除其他旧文件）")

    golden = load_golden()
    present = {lab for _, _, boxes in golden.values() for lab, _ in boxes}
    NAMES = build_names(present)
    CLASSES_COLOR = {i: PALETTE[i % len(PALETTE)] for i in NAMES}
    cid_of = {n: i for i, n in NAMES.items()}
    golden = {stem: (w, h, [(cid_of[lab], c) for lab, c in boxes])
              for stem, (w, h, boxes) in golden.items()}
    n_gold = sum(len(b) for _, _, b in golden.values())

    for sub in ["images", "labels"]:
        for sp in SPLITS:
            (DST / sub / sp).mkdir(parents=True, exist_ok=True)
    (DST / "质检样例").mkdir(exist_ok=True)

    all_stems = [s for sp in SPLITS for s in SPLITS[sp]]
    stem_split = {s: sp for sp, lst in SPLITS.items() for s in lst}
    assert len(all_stems) == len(set(all_stems)), "划分表不能有重复页"
    assert set(golden) | {NO_LABEL_PAGE} == set(all_stems), "划分表与图页清单对不上，请核对 SPLITS"

    img = imread_unicode(SRC_IMG / f"{NO_LABEL_PAGE}.png")
    golden[NO_LABEL_PAGE] = (img.shape[1], img.shape[0], [])
    del img

    stats = {sp: {"tiles": 0, "neg": 0, "pos": 0, "boxes": {c: 0 for c in NAMES},
                  "rot": 0, "clip": 0, "drop": 0} for sp in SPLITS}
    qc_pool = {sp: {"pos": [], "neg": []} for sp in SPLITS}

    for stem in all_stems:
        sp = stem_split[stem]
        W, H, boxes = golden[stem]
        page = imread_unicode(SRC_IMG / f"{stem}.png")
        assert page is not None, f"读图失败 {stem}"
        assert (page.shape[1], page.shape[0]) == (W, H), f"{stem} 尺寸与黄金层不符"
        st = stats[sp]

        for yi, y0 in enumerate(tile_origins(H)):
            for xi, x0 in enumerate(tile_origins(W)):
                crop = page[y0:y0 + TILE, x0:x0 + TILE]
                kept, n_clip, n_drop = clip_boxes_to_tile(boxes, x0, y0)
                st["tiles"] += 1
                st["clip"] += n_clip
                st["drop"] += n_drop
                base = f"{stem}__t{yi:02d}{xi:02d}"
                imwrite_unicode(DST / "images" / sp / f"{base}.png", crop)
                if kept:
                    st["pos"] += 1
                    write_label(DST / "labels" / sp / f"{base}.txt", kept)
                    for cid, _ in kept:
                        st["boxes"][cid] += 1
                    if len(qc_pool[sp]["pos"]) < QC_EVERY_SPLIT:
                        qc_pool[sp]["pos"].append((f"{base}.png", crop.copy(), kept))
                    if sp == "train":  # 旋转派生：仅 train 正 tile
                        for k, deg in enumerate(ROTATIONS, start=1):
                            rot_img = np.ascontiguousarray(np.rot90(crop, k))
                            kh, kw = rot_img.shape[:2]
                            rot_items = [(cid, rotate_points(c, k, TILE, TILE)) for cid, c in kept]
                            rname = f"{base}__r{deg}"
                            imwrite_unicode(DST / "images" / sp / f"{rname}.png", rot_img)
                            write_label(DST / "labels" / sp / f"{rname}.txt", rot_items, kw, kh)
                            st["rot"] += 1
                else:
                    st["neg"] += 1
                    (DST / "labels" / sp / f"{base}.txt").write_text("", encoding="utf-8")
                    if len(qc_pool[sp]["neg"]) < QC_EVERY_SPLIT:
                        qc_pool[sp]["neg"].append((f"{base}.png", crop.copy(), kept))
        print(f"[{sp}] {stem}: 累计 tile={st['tiles']} 含框={st['pos']}")
        del page

    for sp, pool in qc_pool.items():
        for kind in ["pos", "neg"]:
            for name, crop, items in pool[kind]:
                imwrite_unicode(DST / "质检样例" / f"{sp}__{kind}__{name}", render_qc_one(crop, items))

    (DST / "split.json").write_text(json.dumps(SPLITS, ensure_ascii=False, indent=1), encoding="utf-8")
    (DST / "build_config.json").write_text(json.dumps({
        "tile": TILE, "stride": STRIDE, "overlap": round((TILE - STRIDE) / TILE, 3),
        "vis_min": VIS_MIN, "rotations_train_only": ROTATIONS,
        "clip_rule": f"可见面积比>={VIS_MIN}，几何=截交多边形最小外接矩形",
        "classes": NAMES,
        "split": SPLITS,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    yml = [f"path: {DST.as_posix()}", "train: images/train", "val: images/val",
           "test: images/test", "names:"]
    yml += [f"  {cid}: {name}" for cid, name in NAMES.items()]
    (DST / "data.yaml").write_text("\n".join(yml) + "\n", encoding="utf-8")

    write_report(stats, n_gold, args.name)
    print("完成。", {sp: stats[sp]["tiles"] for sp in stats})


def write_report(stats, n_gold: int, name: str) -> None:
    legend = "、".join(f"{COLOR_NAMES[cid % len(COLOR_NAMES)]}={n}" for cid, n in NAMES.items())
    L = [f"# {name} 数据集构建报告（第二步）\n",
         f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ "
         f"脚本：`scripts/step2_build_dataset.py --name {name}`（可复跑）",
         f"> 配置：tile={TILE}、重叠 {(TILE - STRIDE) / TILE:.0%}（与推理切片同参数）、可见比阈值 {VIS_MIN}、"
         f"旋转派生 {ROTATIONS}（仅 train 正 tile）；{len(NAMES)} 类别不合并（{legend}）。\n"]
    L.append("## 一、划分（按张，确定性手工划分，见 split.json）\n")
    L.append("| 源文件 | train | val | test |")
    L.append("|---|---|---|---|")
    src_of = {}
    for sp, lst in SPLITS.items():
        for s in lst:
            src_of.setdefault(s.rsplit("_p", 1)[0], {"train": 0, "val": 0, "test": 0})[sp] += 1
    for src, cc in src_of.items():
        L.append(f"| {src} | {cc['train']} | {cc['val']} | {cc['test']} |")
    L.append("")
    L.append("- 划分理由：test 含唯一真矢量页 `EDS_IR`（考察泛化，其渲染风格与光栅页肉眼近乎一致）；"
             "两张 Z 系 TIF 一张入 train（IR）、一张入 val（AU）；各 split 均覆盖 4 个源文件；"
             "无标注计算表页 `F_p01` 入 train 作整页负样本（已目检确认无框格，满页表格线正是最易误检的背景）。")
    L.append("- 划分表沿自 v1，各版本 test/val 页面固定，跨版本指标可比。")
    L.append("- val/test 仅原生真实 tile，无任何派生变体（评估全真实）。\n")

    L.append("## 二、规模统计\n")
    L.append("| split | tile 数 | 含框 tile | 负 tile | 旋转派生图 | "
             + " | ".join(NAMES.values()) + " | 截断归属 | 丢弃归属 |")
    L.append("|---|" + "---|" * (6 + len(NAMES)))
    for sp, st in stats.items():
        L.append(f"| {sp} | {st['tiles']} | {st['pos']} | {st['neg']} | {st['rot']} | "
                 + " | ".join(str(st["boxes"][c]) for c in NAMES)
                 + f" | {st['clip']} | {st['drop']} |")
    tot_tiles = sum(s["tiles"] for s in stats.values())
    tot_img = tot_tiles + sum(s["rot"] for s in stats.values())
    L.append(f"\n- 图片总数 {tot_img}（原生 tile {tot_tiles} + 旋转派生 {tot_img - tot_tiles}）。")
    L.append(f"- 负 tile 占比 {sum(s['neg'] for s in stats.values()) / tot_tiles:.0%}。")
    L.append("- 截断/丢弃是 (框, tile) 归属口径：截断=可见比 0.65~1（几何取截交多边形），丢弃=相交但可见比不足 0.65 或截交退化；"
             f"两者均不删除黄金层标注（{n_gold} 框不变），只是该归属不产生训练标签。\n")
    L.append("## 三、使用方法\n")
    L.append("```bash")
    L.append("E:/ClaudeFlies/yoloOBB_OCR_qwenvl/.envs/det/python.exe")
    L.append(f"# 训练入口：data = {str((DST / 'data.yaml').as_posix())}")
    L.append("from ultralytics import YOLO; YOLO('yolo11s-obb.pt').train(data=..., imgsz=1280, epochs=100, batch=8)")
    L.append("```")
    L.append("- imgsz=1280 与 tile 原生分辨率 1:1，训练无额外缩放（§3.7 尺度锚点）。")
    L.append("- 风险提示：data.yaml 路径含中文。新版 ultralytics 的 imread 已兼容 Unicode 路径；"
             f"若报找不到图片，把 `数据集/{name}` 整体复制到纯 ASCII 路径即可，标签无需改动。\n")
    L.append("## 四、质检样例\n")
    L.append(f"`数据集/{name}/质检样例/`（每 split 正/负各 2 张叠加图，{legend}）。")

    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"报告：{REPORT}")


if __name__ == "__main__":
    main()
