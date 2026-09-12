"""部署尺度泛化评测——把页图缩到指定宽度，走部署同款切片推理，对照黄金层统计逐类召回。

背景（2026-09-11）：部署反馈原生大图（~9350px）切 1280 tile 能识别，1K 全图切 tile 零检出
——目标线性尺度仅约 1/7~1/9，在 v2/v3 训练分布外。本脚本是该场景的验收工具：
v2 权重跑出基线（预期 1K≈0），v4 训练后同参数复跑，直接看 1K/2K 召回变化。

用法（.envs/det 环境）：
  v2 基线：        ... scripts\\eval_deploy_scale.py --weights "训练输出\\v2_s_1280\\weights\\best.pt"
  v4 验收：        ... --weights "训练输出\\v4_s_1280\\weights\\best.pt"
  原生对照：       ... --widths native          （应≈满召回，验证脚本本身）
  自定义宽度组合：  ... --widths 1024,2048
  评估 val 页：    ... --split val

口径：
- 切片推理与 demo_webapp.slice_predict 逐行同参：TILE=1280、STRIDE=1024、imgsz=1280、
  probiou 跨片 NMS 0.55、regularize w>=h；页宽 <=1280 时单窗口整页（predict 内部灰底 letterbox）
- 页图 = 标注原始图按目标宽 INTER_AREA 缩放；native = 原样不缩
- 匹配：预测与黄金层四角逐类贪心（置信度降序），多边形 IoU>=0.5 记 TP；召回分母=黄金层全部框
产出：训练输出/尺度泛化评测/<时间戳>_<权重名>/  评测报告.md（--viz 另出可视化叠加图）
"""
import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_IMG = ROOT / "数据集" / "标注原始图"
SRC_GOLD = ROOT / "数据集" / "标注黄金层"

TILE = 1280
STRIDE = 1024          # 与 demo_webapp / step2 / 推理切片同参数
NMS_IOU = 0.55         # demo_webapp 跨片合并阈值（probiou）
MATCH_IOU = 0.5        # 预测↔黄金层 TP 判定（多边形 IoU）


def parse_args():
    p = argparse.ArgumentParser(description="部署尺度泛化评测（切片推理 vs 黄金层）")
    p.add_argument("--weights", default=str(ROOT / "训练输出" / "v2_s_1280" / "weights" / "best.pt"),
                   help="任意 .pt 路径（默认 v2 best=部署基线）")
    p.add_argument("--widths", default="1024,2048,native",
                   help="逗号分隔的目标页宽 px；native=原样（默认 1024,2048,native）")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--viz", action="store_true", help="输出叠加图（绿=TP 检出，红=漏检 GT，橙=误检）")
    p.add_argument("--max-pages", type=int, default=0, help="只评前 N 页（0=全部）")
    return p.parse_args()


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    ok, buf = cv2.imencode(path.suffix, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if ok:
        buf.tofile(str(path))


def regularize(points):
    """四角点 -> 规整矩形，与 demo_webapp 同口径：返回 (cx,cy,w,h,angle_deg,corners)，w>=h。"""
    pts = np.asarray(points, dtype=np.float32)
    (cx, cy), (w, h), a = cv2.minAreaRect(pts)
    if w < h:
        w, h = h, w
        a += 90.0
    a %= 180.0
    return float(cx), float(cy), float(w), float(h), float(a), cv2.boxPoints(((cx, cy), (w, h), a))


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    if inter <= 1e-6:
        return 0.0
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / max(union, 1e-6))


def slice_predict(model, img: np.ndarray, conf: float, device):
    """部署同款：整页切片推理 + 跨片 probiou NMS 合并，返回 [(cls_name, conf, corners)]（页坐标系）。"""
    import torch
    from ultralytics.utils.metrics import probiou
    H, W = img.shape[:2]
    xs = sorted(set(list(range(0, max(W - TILE, 0) + 1, STRIDE)) + ([W - TILE] if W > TILE else [])))
    ys = sorted(set(list(range(0, max(H - TILE, 0) + 1, STRIDE)) + ([H - TILE] if H > TILE else [])))
    tiles, origins = [], []
    for y0 in ys:
        for x0 in xs:
            tiles.append(np.ascontiguousarray(img[y0:y0 + TILE, x0:x0 + TILE]))
            origins.append((x0, y0))
    raw = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(tiles), 8):
            results = model.predict(tiles[i:i + 8], conf=conf, imgsz=TILE, device=device, verbose=False)
            for (x0, y0), r in zip(origins[i:i + 8], results):
                if r.obb is None or len(r.obb.cls) == 0:
                    continue
                xywhr = r.obb.xywhr.cpu().numpy()
                for j in range(len(xywhr)):
                    cx, cy, w, h, ang = [float(v) for v in xywhr[j]]
                    corners = cv2.boxPoints(((cx + x0, cy + y0), (w, h), np.degrees(ang)))
                    raw.append((int(r.obb.cls[j]), float(r.obb.conf[j]), corners))
    dt = time.time() - t0
    # 跨片合并：按置信度贪心 probiou NMS（与 demo_webapp 相同）
    raw.sort(key=lambda d: -d[1])
    kept, kept_t = [], None
    for cls, cf, corners in raw:
        reg = regularize(corners)
        whr = torch.tensor([[reg[0], reg[1], reg[2], reg[3], np.radians(reg[4])]],
                           dtype=torch.float32)
        if kept_t is not None and len(kept_t):
            if float(probiou(whr, kept_t).max()) > NMS_IOU:
                continue
        kept.append((cls, cf, reg[5]))
        kept_t = whr if kept_t is None else torch.cat([kept_t, whr])
    return kept, len(tiles), dt


def match_page(dets, gts, match_iou: float):
    """逐类贪心匹配：dets[(cls_name, conf, corners)]，gts[(cls_name, corners)]。
    -> (tp det 下标集合, gt 命中下标集合, fp det 下标集合)"""
    tp_det, hit_gt, fp_det = set(), set(), set()
    by_cls = defaultdict(list)
    for di, (cname, cf, _) in enumerate(dets):
        by_cls[cname].append((cf, di))
    for cname, lst in by_cls.items():
        lst.sort(reverse=True)
        for cf, di in lst:
            corners = dets[di][2]
            best_gi, best_iou = -1, match_iou
            for gi, (gname, gcorners) in enumerate(gts):
                if gname != cname or gi in hit_gt:
                    continue
                iou = poly_iou(corners, gcorners)
                if iou > best_iou:
                    best_gi, best_iou = gi, iou
            if best_gi >= 0:
                tp_det.add(di)
                hit_gt.add(best_gi)
            else:
                fp_det.add(di)
    return tp_det, hit_gt, fp_det


def main():
    args = parse_args()
    from ultralytics import YOLO

    weights = Path(args.weights)
    model = YOLO(str(weights))
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"

    # 页清单以划分表为准：各数据集版本的 split.json 页面一致，向下兼容找已有版本
    split_pages = None
    for v in ["v4", "v3", "v2", "v1"]:
        sj = SRC_GOLD.parent / v / "split.json"
        if sj.exists():
            split_pages = json.loads(sj.read_text(encoding="utf-8"))[args.split]
            break
    if split_pages is None:
        raise SystemExit("找不到任何 数据集/<版本>/split.json；请先跑 step2 构建任一版本")

    gts_all = {}
    for stem in split_pages:
        jf = SRC_GOLD / f"{stem}.json"
        d = json.loads(jf.read_text(encoding="utf-8"))
        gts_all[stem] = [(s["label"], np.asarray(s["points"], dtype=np.float32)) for s in d["shapes"]]
    pages = list(gts_all)
    if args.max_pages:
        pages = pages[:args.max_pages]

    widths = [w.strip() for w in args.widths.split(",") if w.strip()]
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = ROOT / "训练输出" / "尺度泛化评测" / f"{stamp}_{weights.parent.parent.name}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "可视化" if args.viz else None
    if viz_dir:
        viz_dir.mkdir(exist_ok=True)

    names = {int(k): v for k, v in model.names.items()}
    L = [f"# 部署尺度泛化评测（{args.split} 页 × {len(pages)} 张）\n",
         f"> 时间 {datetime.now():%Y-%m-%d %H:%M} ｜ 权重 `{weights}` ｜ conf={args.conf}、"
         f"切片 1280/1024、probiou NMS {NMS_IOU}（与部署同参）｜ TP=多边形IoU>={MATCH_IOU} 逐类贪心\n"]

    for wt in widths:
        L.append(f"## 页宽 = {wt}\n")
        L.append("| 页 | GT 框 | TP | 召回 | 误检 FP | 切片数 | 耗时s |")
        L.append("|---|---|---|---|---|---|---|")
        agg = defaultdict(lambda: {"gt": 0, "tp": 0, "fp": 0})
        tot = {"gt": 0, "tp": 0, "fp": 0, "tiles": 0, "sec": 0.0}
        for stem in pages:
            page = imread_unicode(SRC_IMG / f"{stem}.png")
            assert page is not None, f"读图失败 {stem}"
            H0, W0 = page.shape[:2]
            if wt != "native":
                s = int(wt) / W0
                img = cv2.resize(page, (int(wt), max(1, round(H0 * s))), interpolation=cv2.INTER_AREA)
                back = W0 / img.shape[1]  # 检出坐标放大回原生页坐标再匹配
            else:
                img, back = page, 1.0
            dets, n_tiles, dt = slice_predict(model, img, args.conf, device)
            tot["tiles"] += n_tiles
            tot["sec"] += dt
            gts = gts_all[stem]
            for di, (ci, cf, corners) in enumerate(dets):
                corners = corners * np.float32(back)
                dets[di] = (names[ci], cf, corners)
            tp_det, hit_gt, fp_det = match_page(dets, gts, MATCH_IOU)
            n_gt, tp, fp = len(gts), len(hit_gt), len(fp_det)
            tot["gt"] += n_gt
            tot["tp"] += tp
            tot["fp"] += fp
            for cname, gcorners in gts:
                agg[cname]["gt"] += 1
            for gi in hit_gt:
                agg[gts[gi][0]]["tp"] += 1
            for di in fp_det:
                agg[dets[di][0]]["fp"] += 1
            rec = f"{tp / n_gt:.0%}" if n_gt else "—"
            L.append(f"| {stem} | {n_gt} | {tp} | {rec} | {fp} | {n_tiles} | {dt:.1f} |")
            if viz_dir:
                vis = img.copy()
                for gi, (gname, gcorners) in enumerate(gts):
                    c = np.round(gcorners / back).astype(int)
                    col = (0, 0, 255) if gi not in hit_gt else (160, 160, 160)
                    cv2.polylines(vis, [c], True, col, 2)
                for di, (cname, cf, corners) in enumerate(dets):
                    c = np.round(corners / back).astype(int)
                    col = (0, 255, 0) if di in tp_det else (0, 165, 255)
                    cv2.polylines(vis, [c], True, col, 2)
                imwrite_unicode(viz_dir / f"{wt}__{stem}.png", vis)
            del page
        L.append(f"| **合计** | **{tot['gt']}** | **{tot['tp']}** | "
                 f"**{tot['tp'] / max(tot['gt'], 1):.1%}** | **{tot['fp']}** | {tot['tiles']} | {tot['sec']:.0f} |")
        L.append("")
        L.append("| 类别 | GT | TP | 召回 | FP |")
        L.append("|---|---|---|---|---|")
        for cname in sorted(agg, key=lambda c: -agg[c]["gt"]):
            a = agg[cname]
            L.append(f"| {cname} | {a['gt']} | {a['tp']} | {a['tp'] / max(a['gt'], 1):.0%} | {a['fp']} |")
        L.append("")

    rep = out_dir / "评测报告.md"
    rep.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"报告：{rep}" + (f"（可视化：{viz_dir}）" if viz_dir else ""))


if __name__ == "__main__":
    main()
