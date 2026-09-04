"""第一步：标注清洗与规整——把 标注原始图/ 的四点标注固化为"标注黄金层"。

用法：E:\\ClaudeFlies\\yoloOBB_OCR_qwenvl\\.envs\\det\\python.exe scripts\\step1_clean_annotations.py

输入：数据集/标注原始图/*.json（X-AnyLabeling 四点 quadrilateral，类别不合并）
      数据集/标注原始图/labels.txt（类别清单唯一来源，按行序即类别 id）
输出：数据集/标注黄金层/*.json（LabelMe 兼容，四点已规整为最小外接矩形，可回灌标注工具复核）
      数据集/标注黄金层/golden_summary.csv（逐框明细，供切片/旋转/统计复用）
      数据集/标注黄金层/样例图/<类别>__<图名>__<框序>.png（各类目检裁片）
      数据集/标注清洗报告.md

约定（下游派生脚本共用，详见清洗报告）：
- 类别：id = labels.txt 行序；labels.txt 里定义但还没有标注的类别自动跳过（不入任何统计）
- angle_deg：长边与图像 x 轴夹角，[0,180)，图像坐标系 y 向下、顺时针为正
- w >= h：w 为长边、h 为短边；180° 正反不区分（OBB 自对称，转平后内容判定解决）
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "数据集" / "标注原始图"
DST = ROOT / "数据集" / "标注黄金层"
REPORT = ROOT / "数据集" / "标注清洗报告.md"

def _load_labels() -> list[str]:
    names = [ln.strip() for ln in (SRC / "labels.txt").read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    if not names:
        raise SystemExit("标注原始图/labels.txt 为空，至少要有一个类别")
    return names


VALID_LABELS = _load_labels()
CLASS_ID = {name: i for i, name in enumerate(VALID_LABELS)}

DEGEN_MIN_SIDE = 8.0   # px，短边低于此视为退化框
DISP_WARN = 20.0       # px，规整化角点位移告警阈值（400dpi 下约 1.3mm）
DUP_IOU = 0.70         # 同图两框 IoU 高于此值判疑似重复标注
BOUNDS_TOL = 5.0       # px，越界容差（贴外沿允许极小出界）
CROP_PAD = 40          # 目检裁片四周外扩像素
SAMPLES_PER_CLASS = 8  # 每类目检裁片数量上限


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def regularize(points):
    """四点 -> 最小外接矩形；返回 (cx, cy, w, h, angle_deg, corners, disp_max)。"""
    pts = np.asarray(points, dtype=np.float32)
    (cx, cy), (w, h), a = cv2.minAreaRect(pts)
    if w < h:  # 统一长边为 w、角度归属长边
        w, h = h, w
        a += 90.0
    a %= 180.0
    corners = cv2.boxPoints(((cx, cy), (w, h), a))
    disp = float(np.max(np.min(np.linalg.norm(pts[:, None, :] - corners[None, :, :], axis=2), axis=1)))
    return float(cx), float(cy), float(w), float(h), float(a), corners, disp


def rotated_iou(c1: np.ndarray, c2: np.ndarray) -> float:
    inter, _ = cv2.intersectConvexConvex(c1.astype(np.float32), c2.astype(np.float32))
    if inter <= 1e-6:
        return 0.0
    union = cv2.contourArea(c1) + cv2.contourArea(c2) - inter
    return float(inter / union) if union > 0 else 0.0


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "样例图").mkdir(exist_ok=True)

    json_files = sorted(SRC.glob("*.json"))
    png_names = {p.name for p in SRC.glob("*.png")}
    annotated = {p.stem + ".png" for p in json_files}
    unannotated = sorted(png_names - annotated)

    rows = []          # golden_summary.csv 明细
    anomalies = []     # (文件, 序号, 类型, 详情)
    dup_pairs = []     # (文件, i, j, iou, label_i, label_j)
    per_file = []      # (文件, {类: 数}, 合计)
    disp_all, angle_hist = [], np.zeros(12, dtype=int)
    crops_by_class = {name: [] for name in VALID_LABELS}  # (文件, 局部序, corners)
    golden = {}

    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        W, H = data["imageWidth"], data["imageHeight"]
        shapes = data.get("shapes", [])
        cls_count = {name: 0 for name in VALID_LABELS}
        out_shapes, box_list = [], []

        for idx, s in enumerate(shapes):
            lab = s["label"]
            if lab not in CLASS_ID:
                anomalies.append((jf.name, idx, "未知类别", lab))
                continue
            pts = s.get("points", [])
            if len(pts) != 4:
                anomalies.append((jf.name, idx, "点数≠4", lab))
                continue
            if not np.all(np.isfinite(np.asarray(pts, dtype=np.float64))):
                anomalies.append((jf.name, idx, "坐标含NaN", lab))
                continue

            cx, cy, w, h, a, corners, disp = regularize(pts)
            if min(w, h) < DEGEN_MIN_SIDE:
                anomalies.append((jf.name, idx, "退化框", f"{lab} w={w:.0f} h={h:.0f}"))
                continue
            if (corners[:, 0].min() < -BOUNDS_TOL or corners[:, 1].min() < -BOUNDS_TOL
                    or corners[:, 0].max() > W + BOUNDS_TOL or corners[:, 1].max() > H + BOUNDS_TOL):
                anomalies.append((jf.name, idx, "越界", f"{lab} x[{corners[:,0].min():.0f},{corners[:,0].max():.0f}] y[{corners[:,1].min():.0f},{corners[:,1].max():.0f}]"))

            cls_count[lab] += 1
            disp_all.append(disp)
            angle_hist[int(a // 15) % 12] += 1
            box_list.append((lab, corners))
            rows.append({
                "file": jf.stem, "label": lab, "label_id": CLASS_ID[lab],
                "cx": round(cx, 1), "cy": round(cy, 1), "w": round(w, 1),
                "h": round(h, 1), "angle_deg": round(a, 2),
                "x1": round(corners[0][0], 1), "y1": round(corners[0][1], 1),
                "x2": round(corners[1][0], 1), "y2": round(corners[1][1], 1),
                "x3": round(corners[2][0], 1), "y3": round(corners[2][1], 1),
                "x4": round(corners[3][0], 1), "y4": round(corners[3][1], 1),
                "disp_max_px": round(disp, 2),
                "difficult": bool(s.get("difficult", False)),
            })
            out_shapes.append({
                "label": lab, "score": None,
                "points": [[round(float(x), 1), round(float(y), 1)] for x, y in corners],
                "group_id": s.get("group_id"), "description": s.get("description", ""),
                "difficult": bool(s.get("difficult", False)),
                "shape_type": "quadrilateral", "flags": {},
                "attributes": {"orig_points": pts, "disp_max_px": round(disp, 2)},
                "kie_linking": [],
            })
            crops_by_class[lab].append((jf.stem, idx, corners.copy()))  # 先全收，最后均匀抽样

        for i in range(len(box_list)):
            for jj in range(i + 1, len(box_list)):
                iou = rotated_iou(box_list[i][1], box_list[jj][1])
                if iou > DUP_IOU:
                    dup_pairs.append((jf.name, i, jj, iou, box_list[i][0], box_list[jj][0]))

        golden[jf.name] = {
            "version": "golden-1", "flags": {},
            "shapes": out_shapes,
            "imagePath": data.get("imagePath") or jf.stem + ".png",
            "imageData": None, "imageWidth": W, "imageHeight": H,
            "attributes": {"source": f"标注原始图/{jf.name}", "regularized": True},
        }
        per_file.append((jf.stem, cls_count, sum(cls_count.values())))

    # 写黄金层 JSON + CSV
    for name, g in golden.items():
        (DST / name).write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(DST / "golden_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 目检裁片：每类均匀抽 N 个
    picks = []
    for lab, items in crops_by_class.items():
        n = len(items)
        if n == 0:
            continue
        idxs = sorted({min(int(k * n / SAMPLES_PER_CLASS), n - 1) for k in range(SAMPLES_PER_CLASS)})
        picks.extend((lab, items[k]) for k in idxs)
    need_files = {stem for _, (stem, _, _) in picks}
    loaded = {}
    for stem in sorted(need_files):
        loaded[stem] = imread_unicode(SRC / f"{stem}.png")
    n_crop = {lab: 0 for lab in VALID_LABELS}
    for lab, (stem, idx, corners) in picks:
        img = loaded[stem]
        x0 = max(int(corners[:, 0].min()) - CROP_PAD, 0)
        y0 = max(int(corners[:, 1].min()) - CROP_PAD, 0)
        x1 = min(int(corners[:, 0].max()) + CROP_PAD, img.shape[1])
        y1 = min(int(corners[:, 1].max()) + CROP_PAD, img.shape[0])
        crop = img[y0:y1, x0:x1]
        n_crop[lab] += 1
        imwrite_unicode(DST / "样例图" / f"{lab}__{stem}__i{idx:03d}.png", crop)
    print(f"目检裁片：{ {k: v for k, v in n_crop.items()} }")

    write_report(json_files, unannotated, per_file, anomalies, dup_pairs,
                 disp_all, angle_hist, rows, n_crop)
    print(f"完成：{len(golden)} 个黄金层 JSON，{len(rows)} 个框，异常 {len(anomalies)}，疑似重复 {len(dup_pairs)}")


def write_report(json_files, unannotated, per_file, anomalies, dup_pairs,
                 disp_all, angle_hist, rows, n_crop) -> None:
    L = []
    L.append("# 标注清洗报告（第一步：黄金标注层）\n")
    L.append(f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 脚本：`scripts/step1_clean_annotations.py`（可复跑）")
    L.append("> 输入 `数据集/标注原始图/`，输出 `数据集/标注黄金层/`；原始标注不动，全部下游脚本只读黄金层。\n")

    n_total = len(rows)
    L.append("## 一、总览\n")
    L.append(f"- 输入 {len(json_files)} 个标注 JSON，规整后 {n_total} 个框全部保留，**各类别不合并**"
             f"（用户确认视觉特征有区别）。类别清单以 labels.txt 为准，共 {len(VALID_LABELS)} 个。")
    for lab in VALID_LABELS:
        n = sum(1 for r in rows if r["label"] == lab)
        L.append(f"  - `{lab}`：{n} 个（label_id={CLASS_ID[lab]}）")
    diff = sum(1 for r in rows if r["difficult"])
    L.append(f"- 标记 difficult 的框：{diff} 个（保留在黄金层，切片阶段默认照常入训练）。")
    if unannotated:
        L.append(f"- 无标注 PNG（默认按无框整页、切片时作负样本处理，**待确认非漏标**）：{'、'.join(unannotated)}")
    L.append("")

    L.append("## 二、规整化质量\n")
    arr = np.array(disp_all)
    L.append(f"- 四点→最小外接矩形的角点最大位移：均值 {arr.mean():.1f}px / 中位 {np.median(arr):.1f}px / 最大 {arr.max():.1f}px（400dpi，1mm≈15.7px）。")
    warn = [(f, i) for f, i, t, _ in anomalies if t == "越界"]
    L.append(f"- 位移 > {DISP_WARN:.0f}px 的框见异常清单；越界（容差 {BOUNDS_TOL:.0f}px）{len(warn)} 处。\n")

    L.append("## 三、角度与尺寸分布\n")
    near0 = sum(1 for r in rows if r["angle_deg"] < 5 or r["angle_deg"] >= 175)
    near90 = sum(1 for r in rows if 85 <= r["angle_deg"] < 95)
    other = n_total - near0 - near90
    L.append(f"- 角度（长边，[0,180)）：近水平 {near0} / 近竖直 {near90} / 斜向 {other}。"
             f"斜向占比 {other / n_total:.1%}——合成贴框管线是否上、补多少，以此为准（§3.7）。")
    L.append("- 15° 分箱直方图：")
    L.append("| 区间 | " + " | ".join(f"{i * 15}–{i * 15 + 15}" for i in range(12)) + " |")
    L.append("|---|" + "---|" * 12)
    L.append("| 数量 | " + " | ".join(str(v) for v in angle_hist) + " |\n")
    L.append("| 类别 | 数量 | 长边w 中位 | 短边h 中位 | h 最小 | h 最大 |")
    L.append("|---|---|---|---|---|---|")
    for lab in VALID_LABELS:
        rs = [r for r in rows if r["label"] == lab]
        if not rs:
            continue
        ws = sorted(r["w"] for r in rs)
        hs = sorted(r["h"] for r in rs)
        L.append(f"| {lab} | {len(rs)} | {ws[len(ws)//2]:.0f} | {hs[len(hs)//2]:.0f} | {hs[0]:.0f} | {hs[-1]:.0f} |")
    L.append("")

    L.append("## 四、逐文件框数（标注一致性参考）\n")
    L.append("| 图页 | " + " | ".join(VALID_LABELS) + " | 合计 |")
    L.append("|---|" + "---|" * (len(VALID_LABELS) + 1))
    for stem, cc, tot in per_file:
        L.append(f"| {stem} | " + " | ".join(str(cc[lab]) for lab in VALID_LABELS) + f" | {tot} |")
    L.append("")

    L.append("## 五、异常清单\n")
    if not anomalies and not dup_pairs:
        L.append("无。\n")
    else:
        if anomalies:
            L.append(f"**格式/几何异常（{len(anomalies)} 条，均已跳过不入黄金层）**\n")
            L.append("| 文件 | 框序 | 类型 | 详情 |")
            L.append("|---|---|---|---|")
            for f, i, t, d in anomalies:
                L.append(f"| {f} | {i} | {t} | {d} |")
            L.append("")
        if dup_pairs:
            L.append(f"**疑似重复标注（IoU > {DUP_IOU}，已保留，请目检确认是否删一个）**\n")
            L.append("| 文件 | 框i | 框j | IoU | 类别i | 类别j |")
            L.append("|---|---|---|---|---|---|")
            for f, i, j, iou, li, lj in dup_pairs:
                L.append(f"| {f} | {i} | {j} | {iou:.2f} | {li} | {lj} |")
            L.append("")

    L.append("## 六、目检样例（每类随机抽 8 个，裁片含外扩 40px）\n")
    for lab in VALID_LABELS:
        if n_crop.get(lab):
            L.append(f"\n**{lab}**：")
            for p in sorted((DST / "样例图").glob(f"{lab}__*.png"))[:SAMPLES_PER_CLASS]:
                L.append(f"![{p.name}](标注黄金层/样例图/{p.name})")
    L.append("")

    L.append("## 七、约定记录（下游共用）\n")
    L.append("- 类别 id：" + "、".join(f"{i}={n}" for i, n in enumerate(VALID_LABELS))
             + "；labels.txt 定义但尚无标注的类别自动空缺，不占数据集类别位。")
    L.append("- 角度：长边与 x 轴夹角，[0,180)，y 向下顺时针为正；w≥h；180° 正反不区分。")
    L.append("- 黄金层 JSON 为 LabelMe 兼容格式（`attributes.orig_points` 保留规整前四点备查），可直接回灌 X-AnyLabeling 复核。")
    L.append("- 逐框明细见 `标注黄金层/golden_summary.csv`（cx/cy/w/h/angle + 四角点 + 位移）。")
    L.append(f"- 规整化告警阈值：位移 {DISP_WARN:.0f}px、退化短边 {DEGEN_MIN_SIDE:.0f}px、重复 IoU {DUP_IOU}、越界容差 {BOUNDS_TOL:.0f}px。\n")
    L.append("## 八、下一步\n")
    L.append("按「张」划分 7:2:1 → 切片派生（与推理同参数）→ 90° 倍数旋转派生（仅 train）→ YOLO-OBB 转换。")

    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"报告：{REPORT}")


if __name__ == "__main__":
    main()
