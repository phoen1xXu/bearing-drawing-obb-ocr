"""第二步：构建训练数据集——按张划分 + 原生 tile 切片派生 + 尺度档派生 + 90° 旋转派生 + YOLO-OBB 转换。

用法：E:\\ClaudeFlies\\yoloOBB_OCR_qwenvl\\.envs\\det\\python.exe scripts\\step2_build_dataset.py --name v2
      （数据集名必须显式指定，防误覆盖已有版本；目录已存在时须加 --force 才允许重建）
v4 起支持尺度档：--scale-tiers s50,s33,s25,full；冒烟可用 --pages 只构建部分页。

输入：数据集/标注黄金层/（第一步产物）+ 数据集/标注原始图/*.png + 标注原始图/labels.txt
输出：数据集/<name>/
      images/{train,val,test,scaleval}/  labels/{train,val,test,scaleval}/   data.yaml [data_scaleval.yaml]
      split.json / build_config.json / 质检样例/
      数据集/<name>构建报告.md

关键约定（§3.7，2026-09-11 v4 修订）：
- 训练单元 = 原生分辨率 tile，与推理切片同参数（1280、20% 重叠）
- 【v4 修订】原「禁止整图缩小样本入训练」放宽为受控尺度档：部署端 1K 全图切片视图在 v2/v3
  训练分布外（线性尺度约 1/7~1/9，零检出根因）。尺度档 = 在原生图上开 1280/f 的窗再
  INTER_AREA 缩回 1280，像素上等价于「整页缩到 1/f 后按同参数切片」；full 档 = 整页
  letterbox 进 1280 画布（灰底 114，与 ultralytics predict 同款），与部署端 1K 全图
  单窗口视图严格同构。窗口超过页宽/页高的档对该页跳过（full 档兜底）。
- 按「张」划分 7:2:1；val/test 只放原生真实 tile（跨版本指标可比），val 页的各尺度档
  进 scaleval 单独度量尺度泛化；test 页不加档（部署尺度验收走 eval_deploy_scale.py）
- 旋转派生（90/180/270）仅进 train、仅旋转让框的（正）tile，各尺度档同规则；负 tile 不旋
- 框被切边：可见面积比 >= VIS_MIN 才归属该 tile，几何取截交多边形的最小外接矩形；
  MIN_SIDE 按缩放后的 tile 空间判定
- 无框 tile（标题栏/参数表等）保留作背景负样本，空 txt
- 类别：以 labels.txt 行序为 id；在黄金层没有框的类别不纳入数据集
- 尺度档命名：<page>__s50__t{行}{列} / <page>__full，step3 以 __ 后第 1 段识别尺度家族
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
MIN_SIDE = 2.0         # 截交后最小外接矩形短边（tile 空间）低于此丢弃
ROTATIONS = (90, 180, 270)
PALETTE = [(0, 0, 255), (0, 180, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255),
           (255, 255, 0), (128, 128, 128)]  # BGR；前 3 色与 v1 一致
COLOR_NAMES = ["红", "绿", "蓝", "黄", "紫", "青", "灰"]
NO_LABEL_PAGE = "F-581621.02.TR2_N1_p01"  # 无标注计算表页（已目检确认），整页负样本

# v4 尺度档（唯一权威定义，step3 以家族名从这里查缩放因子；full=None 按页宽另算）
# 因子取整后恰为 1280/3840=1/3 等，保证 nominal 因子 == 实际增益（TILE/win）
SCALE_TIERS: dict[str, float | None] = {"native": 1.0, "s50": 0.5, "s33": 1.0 / 3.0,
                                        "s25": 0.25, "full": None}
LETTERBOX_PAD = 114    # full 档画布灰底，与 ultralytics predict LetterBox 一致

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

QC_EVERY_SPLIT = 2  # 每 (split, 尺度档) 叠加框渲染的正/负 tile 各取几张


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    ok, buf = cv2.imencode(path.suffix, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if ok:
        buf.tofile(str(path))


def tile_origins(size: int, win: int = TILE, stride: int = STRIDE) -> list[int]:
    if size <= win:
        return [0]
    n = max(1, math.ceil((size - win) / stride) + 1)
    return sorted({int(round(v)) for v in np.linspace(0, size - win, n)})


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


def clip_boxes_to_tile(boxes, x0: float, y0: float, win: int = TILE, gain: float = 1.0):
    """-> ([(cid, tile局部四角(已乘 gain 到 1280 空间))], 截断计数, 丢弃计数)。

    几何在原生页坐标系做截交（VIS_MIN 是面积比、与尺度无关），短边阈值按
    缩放后的 tile 空间（原生短边 × gain）判定，保证各档一致性。
    """
    kept, n_clip, n_drop = [], 0, 0
    tile_poly = np.array([[x0, y0], [x0 + win, y0], [x0 + win, y0 + win], [x0, y0 + win]],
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
        if min(w, h) * gain < MIN_SIDE:
            n_drop += 1
            continue
        local = (cv2.boxPoints(((cx, cy), (w, h), ang)) - [x0, y0]) * gain
        np.clip(local, 0.0, float(TILE), out=local)
        kept.append((cid, local))
    return kept, n_clip, n_drop


def fullpage_view(page: np.ndarray, boxes):
    """full 档：整页 letterbox 进 1280 画布（灰底 114），与部署端 1K 全图单窗口视图同构。

    -> (画布, [(cid, 四角)], 丢弃数)。整页全部可见，无 VIS_MIN 截断问题。
    """
    H, W = page.shape[:2]
    s = min(TILE / W, TILE / H)
    cw, ch = int(round(W * s)), int(round(H * s))
    canvas = np.full((TILE, TILE, 3), LETTERBOX_PAD, np.uint8)
    px, py = (TILE - cw) // 2, (TILE - ch) // 2
    canvas[py:py + ch, px:px + cw] = cv2.resize(page, (cw, ch), interpolation=cv2.INTER_AREA)
    kept, n_drop = [], 0
    for cid, corners in boxes:
        local = corners * np.float32(s) + np.float32([px, py])
        (_, _,), (w, h), _ = cv2.minAreaRect(local.astype(np.float32))
        if min(w, h) < MIN_SIDE:
            n_drop += 1
            continue
        kept.append((cid, np.clip(local, 0.0, float(TILE))))
    return canvas, kept, n_drop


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


def parse_args():
    ap = argparse.ArgumentParser(description="按黄金层标注构建 YOLO-OBB 切片数据集")
    ap.add_argument("--name", required=True, help="数据集名（如 v4），输出到 数据集/<name>/")
    ap.add_argument("--force", action="store_true", help="输出目录已存在时允许覆盖重建")
    ap.add_argument("--scale-tiers", default="", dest="scale_tiers",
                    help="v4 尺度档（逗号分隔，native 恒含）：s50,s33,s25,full；缺省=仅原生（v2/v3 行为）")
    ap.add_argument("--pages", default="",
                    help="冒烟用：只构建这些页（逗号分隔 stem），跳过划分完整性断言")
    return ap.parse_args()


def main() -> None:
    global NAMES, CLASSES_COLOR, DST, REPORT
    args = parse_args()

    tier_tokens = [t.strip() for t in args.scale_tiers.split(",") if t.strip()]
    bad = [t for t in tier_tokens if t not in SCALE_TIERS]
    if bad:
        sys.exit(f"未知尺度档 {bad}，可选 {list(SCALE_TIERS)}")
    tier_list = [("native", SCALE_TIERS["native"])] + [(t, SCALE_TIERS[t]) for t in tier_tokens]
    has_tiers = bool(tier_tokens)
    page_filter = [p.strip() for p in args.pages.split(",") if p.strip()]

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

    all_stems = [s for sp in SPLITS for s in SPLITS[sp]]
    stem_split = {s: sp for sp, lst in SPLITS.items() for s in lst}
    assert len(all_stems) == len(set(all_stems)), "划分表不能有重复页"
    if page_filter:
        missing = [p for p in page_filter if p not in stem_split]
        assert not missing, f"--pages 里有划分表之外的页: {missing}"
        all_stems = [s for s in all_stems if s in page_filter]
        print(f"[冒烟] 只构建 {len(all_stems)} 页: {all_stems}")
    else:
        assert set(golden) | {NO_LABEL_PAGE} == set(stem_split), "划分表与图页清单对不上，请核对 SPLITS"

    out_splits = list(SPLITS) + (["scaleval"] if has_tiers else [])
    for sub in ["images", "labels"]:
        for sp in out_splits:
            (DST / sub / sp).mkdir(parents=True, exist_ok=True)
    (DST / "质检样例").mkdir(exist_ok=True)

    img = imread_unicode(SRC_IMG / f"{NO_LABEL_PAGE}.png")
    golden[NO_LABEL_PAGE] = (img.shape[1], img.shape[0], [])
    del img

    # stats / qc_pool 按 (split, 尺度档) 分桶
    stats = {(sp, tn): {"tiles": 0, "neg": 0, "pos": 0, "boxes": {c: 0 for c in NAMES},
                        "rot": 0, "clip": 0, "drop": 0}
             for sp in SPLITS for tn, _ in tier_list}
    if has_tiers:
        for tn, _ in tier_list:
            stats[("scaleval", tn)] = {"tiles": 0, "neg": 0, "pos": 0,
                                       "boxes": {c: 0 for c in NAMES}, "rot": 0, "clip": 0, "drop": 0}
    qc_pool: dict = {}

    def out_split_of(sp: str, tname: str):
        if tname == "native":
            return sp
        return "train" if sp == "train" else ("scaleval" if sp == "val" else None)

    skipped: list[str] = []

    for stem in all_stems:
        sp = stem_split[stem]
        W, H, boxes = golden[stem]
        page = imread_unicode(SRC_IMG / f"{stem}.png")
        assert page is not None, f"读图失败 {stem}"
        assert (page.shape[1], page.shape[0]) == (W, H), f"{stem} 尺寸与黄金层不符"

        for tname, f in tier_list:
            out_sp = out_split_of(sp, tname)
            if out_sp is None:
                continue  # test 页不加档：部署尺度验收走 eval_deploy_scale.py
            if tname == "full":
                crop, kept, n_drop = fullpage_view(page, boxes)
                n_clip = 0
                base = f"{stem}__full"
            else:
                win = round(TILE / f) if f < 1.0 else TILE
                stride_f = round(STRIDE / f) if f < 1.0 else STRIDE
                if f < 1.0 and min(W, H) < win:
                    skipped.append(f"{stem}/{tname}(页{W}x{H}<窗{win})")
                    continue
                gain = TILE / win
                xs, ys = tile_origins(W, win, stride_f), tile_origins(H, win, stride_f)
                pre = stem if tname == "native" else f"{stem}__{tname}"
                for yi, y0 in enumerate(ys):
                    for xi, x0 in enumerate(xs):
                        crop = page[y0:y0 + win, x0:x0 + win]
                        if win != TILE:
                            crop = cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_AREA)
                        kept, n_clip, n_drop = clip_boxes_to_tile(boxes, x0, y0, win, gain)
                        base = f"{pre}__t{yi:02d}{xi:02d}"
                        emit_tile(out_sp, tname, base, crop, kept, n_clip, n_drop,
                                  stats, qc_pool)
                continue
            emit_tile(out_sp, tname, base, crop, kept, n_clip, n_drop, stats, qc_pool)

        print(f"[{sp}] {stem}: 完成 {len(tier_list)} 档")
        del page

    for (sp, _tn), pool in qc_pool.items():
        for kind in ["pos", "neg"]:
            for name, crop, items in pool[kind]:
                imwrite_unicode(DST / "质检样例" / f"{sp}__{_tn}__{kind}__{name}",
                                render_qc_one(crop, items))

    (DST / "split.json").write_text(json.dumps(SPLITS, ensure_ascii=False, indent=1), encoding="utf-8")
    (DST / "build_config.json").write_text(json.dumps({
        "tile": TILE, "stride": STRIDE, "overlap": round((TILE - STRIDE) / TILE, 3),
        "vis_min": VIS_MIN, "rotations_train_only": ROTATIONS,
        "clip_rule": f"可见面积比>={VIS_MIN}，几何=截交多边形最小外接矩形；短边阈值按 tile 空间",
        "scale_tiers": tier_tokens or ["仅原生（v2/v3 行为）"],
        "scale_tier_gain": {tn: (round(f, 4) if f is not None else f"整页letterbox(灰底{LETTERBOX_PAD})")
                            for tn, f in tier_list},
        "scaleval": "val 页各尺度档（train 页档进 train；test 页不加档）",
        "pages_filter": page_filter or "全部",
        "classes": NAMES,
        "split": SPLITS,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    yml = [f"path: {DST.as_posix()}", "train: images/train", "val: images/val",
           "test: images/test", "names:"]
    yml += [f"  {cid}: {name}" for cid, name in NAMES.items()]
    (DST / "data.yaml").write_text("\n".join(yml) + "\n", encoding="utf-8")
    if has_tiers:
        yml_sv = [f"path: {DST.as_posix()}", "train: images/train", "val: images/scaleval",
                  "test: images/scaleval", "# 尺度泛化评估用：val 页的非原生尺度档，训练别用它当 val", "names:"]
        yml_sv += [f"  {cid}: {name}" for cid, name in NAMES.items()]
        (DST / "data_scaleval.yaml").write_text("\n".join(yml_sv) + "\n", encoding="utf-8")

    write_report(stats, n_gold, args.name, tier_tokens, skipped, bool(page_filter))
    print("完成。", {f"{sp}/{tn}": st["tiles"] for (sp, tn), st in stats.items()})


def emit_tile(out_sp: str, tname: str, base: str, crop: np.ndarray, kept, n_clip: int,
              n_drop: int, stats: dict, qc_pool: dict) -> None:
    """落盘单张 tile：写图写标签、记账、QC 采样、train 正 tile 旋转派生。"""
    key = (out_sp, tname)
    if key not in qc_pool:
        qc_pool[key] = {"pos": [], "neg": []}
    st = stats[key]
    st["tiles"] += 1
    st["clip"] += n_clip
    st["drop"] += n_drop
    imwrite_unicode(DST / "images" / out_sp / f"{base}.png", crop)
    if kept:
        st["pos"] += 1
        write_label(DST / "labels" / out_sp / f"{base}.txt", kept)
        for cid, _ in kept:
            st["boxes"][cid] += 1
        if len(qc_pool[key]["pos"]) < QC_EVERY_SPLIT:
            qc_pool[key]["pos"].append((f"{base}.png", crop.copy(), kept))
        if out_sp == "train":  # 旋转派生：仅 train 正 tile，各尺度档同规则
            for k, deg in enumerate(ROTATIONS, start=1):
                rot_img = np.ascontiguousarray(np.rot90(crop, k))
                kh, kw = rot_img.shape[:2]
                rot_items = [(cid, rotate_points(c, k, TILE, TILE)) for cid, c in kept]
                rname = f"{base}__r{deg}"
                imwrite_unicode(DST / "images" / out_sp / f"{rname}.png", rot_img)
                write_label(DST / "labels" / out_sp / f"{rname}.txt", rot_items, kw, kh)
                st["rot"] += 1
    else:
        st["neg"] += 1
        (DST / "labels" / out_sp / f"{base}.txt").write_text("", encoding="utf-8")
        if len(qc_pool[key]["neg"]) < QC_EVERY_SPLIT:
            qc_pool[key]["neg"].append((f"{base}.png", crop.copy(), kept))


def write_report(stats, n_gold: int, name: str, tier_tokens: list[str],
                 skipped: list[str], partial: bool) -> None:
    legend = "、".join(f"{COLOR_NAMES[cid % len(COLOR_NAMES)]}={n}" for cid, n in NAMES.items())
    tier_note = ("尺度档 " + "、".join(tier_tokens)) if tier_tokens else "仅原生档（v2/v3 行为）"
    L = [f"# {name} 数据集构建报告（第二步）\n",
         f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ "
         f"脚本：`scripts/step2_build_dataset.py --name {name}`"
         + (f" --scale-tiers {','.join(tier_tokens)}" if tier_tokens else "")
         + (" --pages …（冒烟，部分页）" if partial else "") + "（可复跑）",
         f"> 配置：tile={TILE}、重叠 {(TILE - STRIDE) / TILE:.0%}（与推理切片同参数）、可见比阈值 {VIS_MIN}、"
         f"旋转派生 {ROTATIONS}（仅 train 正 tile）；{len(NAMES)} 类别不合并（{legend}）；{tier_note}。\n"]

    if tier_tokens:
        L.append("## 〇、v4 尺度档说明（2026-09-11 泛化修复）\n")
        L.append("- 部署端 1K 全图切片推理零检出的根因：v2/v3 只见过原生尺度（约 9350px 宽页切 1280 tile），"
                 "1K 全图目标线性尺寸仅约 1/7~1/9，在训练分布外；Ultralytics 默认 scale(±50%)/mosaic 增广"
                 "下探极限约 1/4，够不着该档。")
        L.append("- 尺度档实现 = 原生图上开 `1280/f` 的窗 + INTER_AREA 缩回 1280（像素等价于整页缩放后切片，"
                 "免渲染中间大图、免标签迁移）；`full` 档 = 整页 letterbox 进 1280 画布（灰底 114，"
                 "与 ultralytics predict 同款），与部署端「1K 全图→单窗口→imgsz=1280 推理」视图严格同构。")
        L.append("- val/test 保持全原生（跨版本可比）；val 页各档进 `scaleval` 供尺度泛化单独评估"
                 "（data_scaleval.yaml）；test 页不加档，部署尺度验收走 `scripts/eval_deploy_scale.py`。")
        L.append("- §3.7 原「禁止整图缩小样本入训练」自 v4 起修订为上述受控尺度档；其余约定不变。\n")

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
    L.append("- 划分理由：test 含唯一真矢量页 `EDS_IR`（考察泛化）；两张 Z 系 TIF 一张入 train（IR）、"
             "一张入 val（AU）；各 split 均覆盖 4 个源文件；无标注计算表页 `F_p01` 入 train 作整页负样本。")
    L.append("- 划分表沿自 v1，各版本 test/val 页面固定，跨版本指标可比。")
    L.append("- val/test 仅原生真实 tile，无任何派生变体（评估全真实）；尺度泛化由 scaleval 与部署路径评测单独度量。\n")

    L.append("## 二、规模统计（按 split × 尺度档）\n")
    L.append("| split | 档 | tile 数 | 含框 tile | 负 tile | 旋转派生图 | "
             + " | ".join(NAMES.values()) + " | 截断 | 丢弃 |")
    L.append("|---|" + "---|" * (6 + len(NAMES)))
    for sp in list(SPLITS) + (["scaleval"] if ("scaleval", "native") in stats or
                              any(k[0] == "scaleval" for k in stats) else []):
        for tn in ["native"] + tier_tokens:
            key = (sp, tn)
            if key not in stats or stats[key]["tiles"] == 0:
                continue
            st = stats[key]
            L.append(f"| {sp} | {tn} | {st['tiles']} | {st['pos']} | {st['neg']} | {st['rot']} | "
                     + " | ".join(str(st["boxes"][c]) for c in NAMES)
                     + f" | {st['clip']} | {st['drop']} |")
    tot_tiles = sum(s["tiles"] for s in stats.values())
    tot_img = tot_tiles + sum(s["rot"] for s in stats.values())
    tr_imgs = sum(stats[k]["tiles"] + stats[k]["rot"] for k in stats if k[0] == "train")
    L.append(f"\n- 图片总数 {tot_img}（tile {tot_tiles} + 旋转派生 {tot_img - tot_tiles}）；"
             f"其中 train {tr_imgs} 张。")
    tot_tr_tiles = sum(stats[k]["tiles"] for k in stats if k[0] == "train")
    tot_tr_neg = sum(stats[k]["neg"] for k in stats if k[0] == "train")
    if tot_tr_tiles:
        L.append(f"- train 负 tile 占比 {tot_tr_neg / tot_tr_tiles:.0%}。")
    L.append("- 截断/丢弃是 (框, tile) 归属口径：截断=可见比 0.65~1（几何取截交多边形），"
             "丢弃=相交但可见比不足 0.65 或截交/短边退化（短边按缩放后 tile 空间判）；"
             f"两者均不删除黄金层标注（{n_gold} 框不变），只是该归属不产生训练标签。")
    if skipped:
        L.append(f"- 档位跳过（窗口超过页宽/页高）：{'；'.join(skipped)}")
    if partial:
        L.append("- 注意：本次为 --pages 冒烟构建，只含部分页，不可用于训练。")
    L.append("")
    L.append("## 三、使用方法\n")
    L.append("```bash")
    L.append("E:/ClaudeFlies/yoloOBB_OCR_qwenvl/.envs/det/python.exe")
    L.append(f"# 训练入口：data = {str((DST / 'data.yaml').as_posix())}")
    L.append("from ultralytics import YOLO; YOLO('yolo11s-obb.pt').train(data=..., imgsz=1280, epochs=100, batch=4)")
    if tier_tokens:
        L.append(f"# 尺度泛化评估：yolo obb val data={str((DST / 'data_scaleval.yaml').as_posix())} split=val model=<best.pt>")
        L.append("# 部署路径验收：scripts/eval_deploy_scale.py（1K 全图切片推理 vs 黄金层）")
    L.append("```")
    L.append("- imgsz=1280 与 tile 原生分辨率 1:1，训练无额外缩放（尺度覆盖已由数据档承担，"
             "Ultralytics 默认 mosaic/scale 增广保持默认值即可）。")
    L.append("- 风险提示：data.yaml 路径含中文。新版 ultralytics 的 imread 已兼容 Unicode 路径；"
             f"若报找不到图片，把 `数据集/{name}` 整体复制到纯 ASCII 路径即可，标签无需改动。\n")
    L.append("## 四、质检样例")
    L.append(f"`数据集/{name}/质检样例/`（每 split×档 正/负各 2 张叠加图，{legend}）；"
             "重点目检 s25/full 档：小字号线宽变细后框是否仍可辨、叠加框是否贴合。")

    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"报告：{REPORT}")


if __name__ == "__main__":
    main()
