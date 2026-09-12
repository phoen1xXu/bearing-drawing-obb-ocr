"""第三步：合成扩充——copy-paste 实例合成 + 光度退化副本，只进 train，val/test 永不合成。

用法（.envs/det 环境）：
  冒烟测试（少量验证流程与贴图效果）：... scripts\\step3_synthesize.py --name v3 --smoke
  正式生成：                          ... scripts\\step3_synthesize.py --name v3

输入：数据集/<name>/（step2 产物：images/train、labels/train、split.json）
      数据集/标注黄金层/golden_summary.csv（供体实例来源）+ 数据集/标注原始图/*.png
输出：images/train、labels/train 增量 `__cp*`（copy-paste）与 `__dg*`（退化副本）文件
      数据集/<name>/合成样例/（QC 叠加图）+ 数据集/<name>合成报告.md

关键约定（2026-09-08 与用户商定的 v3 造数据方案；2026-09-11 v4 修订缩放条款）：
- 供体只取 train 划分页（val/test 实例像素不进 train，防泄漏）；旋转派生 tile 不做宿主
- 掩膜贴图：只拷贝实例旋转矩形内像素（2px 膨胀+3x3 羽化），不夹带周边背景与邻近框
- 【v4 修订】原「不做任何缩放」改为：供体随宿主尺度家族等比缩放（INTER_AREA），同族才贴
  ——s50/s33/s25/full 宿主只贴同步缩小后的供体，线宽/字号与宿主页保持一致；仅 90° 倍数整体旋转
- 落点约束：距 tile 边≥12px、距既有框外接盒≥15px、落点区域≥97% 近白像素（空白处）
- 类别配额按 v2 test 错误分析定向：框格1 补漏检、框格3/4 补稀有，其余少量
- 退化只动光度不动几何（标签零改动）：JPEG/模糊/噪声/亮度对比度/gamma/暗角随机 1-2 项
- 确定性种子可复跑：重跑先清掉本脚本产物（__cp*、__dg*）再重新生成
- step2 --force 重建数据集后，必须重跑本脚本（step2 只认黄金层，不认识合成文件）
"""
import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from step2_build_dataset import SCALE_TIERS  # 尺度档唯一定义处，家族增益与 step2 实际一致

ROOT = Path(__file__).resolve().parent.parent

PAD_DONOR = 6       # 供体裁片在实例外接盒四周的外扩 px
MASK_DILATE = 2     # 掩膜膨胀 px（把框线本身包进来）
BLANK_THRESH = 190  # 近白判定灰度阈值
BLANK_RATIO = 0.97  # 落点区域近白像素占比下限
MIN_EDGE = 12       # 贴图距 tile 边最小距离 px
BOX_MARGIN = 15     # 贴图距既有框外接盒最小距离 px
MAX_PER_TILE = 2    # 单个宿主 tile 最多贴几个实例
TRY_CANDIDATES = 40 # 每个实例的落点尝试次数
TRY_HOSTS = 60      # 每个实例最多换多少个宿主
NEG_FRAC = 0.6      # 负 tile 宿主占比（正 tile 40%）
REUSE_CAP = 4       # 单个供体实例最多复用次数
DEGRADE_N = 200     # 退化副本张数（正 tile 中采样）

# 定向配额：类别 → 追加实例数（train tile 口径基数见 v3 构建报告）
TARGETS = {"框格1": 160, "框格3": 140, "框格4": 140, "框格6": 40,
           "框格": 30, "框格2": 30, "框格5": 30}

PALETTE = [(0, 0, 255), (0, 180, 0), (255, 0, 0), (0, 255, 255),
           (255, 0, 255), (255, 255, 0), (128, 128, 128)]  # BGR，与 step2 一致


def parse_args():
    p = argparse.ArgumentParser(description="copy-paste 合成 + 光度退化（版本参数化）")
    p.add_argument("--name", required=True, help="数据集版本名（如 v3）")
    p.add_argument("--seed", type=int, default=20260908)
    p.add_argument("--smoke", action="store_true", help="小规模试跑：每类配额降到 1/10、退化 10 张")
    p.add_argument("--dry-run", action="store_true", help="只统计与规划，不写文件")
    return p.parse_args()


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def load_names(src: Path) -> dict[int, str]:
    names = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return {i: n for i, n in enumerate(names)}


def read_gt_quads(lbl_path: Path, tile_size: int) -> list[tuple[int, np.ndarray]]:
    """读 YOLO-OBB 标签 → [(cls, 像素四角 4x2)]；文件缺失/为空返回 []。"""
    out = []
    if not lbl_path.exists():
        return out
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) != 9:
            continue
        pts = np.array(list(map(float, t[1:]))).reshape(4, 2) * tile_size
        out.append((int(t[0]), pts))
    return out


def write_gt(lbl_path: Path, quads: list[tuple[int, np.ndarray]], tile_size: int) -> None:
    lines = []
    for cls, pts in quads:
        norm = np.asarray(pts).reshape(-1) / tile_size
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in norm))
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def rot90_points(pts: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    """与 np.rot90(patch, k) 严格同步的点坐标变换（x=列、y=行、y 向下）。"""
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    for _ in range(k % 4):
        x, y = y, w - 1 - x
        w, h = h, w
    return np.stack([x, y], axis=1)


def png_size(path: Path) -> tuple[int, int]:
    """直读 PNG IHDR 宽高（免整图解码，页图 ~190MB）。"""
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"不是 PNG: {path}"
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def family_gain(stem: str, page_dims: dict[str, tuple[int, int]]) -> float:
    """宿主 tile 的尺度家族增益（与 step2 实际 gain 一致）。

    命名：<page>__t.. =原生 1.0；<page>__s50__t.. = 0.5；<page>__full = 整页 letterbox
    内容增益 1280/max(W,H)（step2 fullpage_view 同式）。
    """
    parts = stem.split("__")
    tok = parts[1] if len(parts) > 1 else "native"
    if tok == "full":
        W, H = page_dims[parts[0]]
        return 1280.0 / max(W, H)
    return float(SCALE_TIERS.get(tok, 1.0))


class Donor:
    __slots__ = ("cls", "patch", "mask", "corners", "uses")

    def __init__(self, cls, patch, mask, corners):
        self.cls, self.patch, self.mask, self.corners = cls, patch, mask, corners
        self.uses = 0


def scaled_donor(d: Donor, g: float, memo: dict) -> Donor:
    """供体按宿主家族增益缩放（patch INTER_AREA / mask 最近邻 / 四角同步），带记忆化。"""
    if g == 1.0:
        return d
    key = (id(d), round(g, 4))
    if key not in memo:
        ph, pw = d.patch.shape[:2]
        nw, nh = max(1, round(pw * g)), max(1, round(ph * g))
        patch = cv2.resize(d.patch, (nw, nh), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(d.mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        memo[key] = Donor(d.cls, patch, mask, d.corners * g)
    return memo[key]


def extract_donors(train_pages, cls_id, needed, gold_by_page):
    """按页读原始图，裁出掩膜供体 {类别名: [Donor]}；只裁有需求的类别。"""
    donors: dict[str, list[Donor]] = defaultdict(list)
    for page in train_pages:
        if all(len(donors.get(c, [])) >= needed[c] * REUSE_CAP for c in needed):
            break  # 各类供体池都建满了
        rows = [r for r in gold_by_page.get(page, []) if r["label"] in needed]
        if not rows:
            continue
        img = imread_unicode(ROOT / "数据集" / "标注原始图" / f"{page}.png")
        if img is None:
            print(f"[warn] 读不到页图 {page}，跳过该页供体")
            continue
        H, W = img.shape[:2]
        for r in rows:
            if len(donors[r["label"]]) >= needed[r["label"]] * REUSE_CAP:
                continue
            corners = np.array([[r["x1"], r["y1"]], [r["x2"], r["y2"]],
                                [r["x3"], r["y3"]], [r["x4"], r["y4"]]], dtype=np.float32)
            x0 = int(np.floor(corners[:, 0].min())) - PAD_DONOR
            y0 = int(np.floor(corners[:, 1].min())) - PAD_DONOR
            x1 = int(np.ceil(corners[:, 0].max())) + PAD_DONOR
            y1 = int(np.ceil(corners[:, 1].max())) + PAD_DONOR
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue
            patch = img[y0:y1, x0:x1].copy()
            local = corners - np.array([x0, y0], dtype=np.float32)
            mask = np.zeros(patch.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.round(local).astype(np.int32)], 255)
            mask = cv2.dilate(mask, np.ones((MASK_DILATE * 2 + 1,) * 2, np.uint8))
            donors[r["label"]].append(Donor(cls_id[r["label"]], patch, mask, local))
        del img
    return donors


def plan_instances(donors, needed, rng):
    """按配额从供体池抽样（含复用，封顶 REUSE_CAP），返回贴图任务列表。"""
    plan = []
    for cname, n in needed.items():
        pool = donors.get(cname, [])
        if not pool:
            print(f"[warn] 类别 {cname} 无可用供体，配额 {n} 放弃")
            continue
        order = list(range(len(pool)))
        rng.shuffle(order)
        i = 0
        while n > 0:
            d = pool[order[i % len(order)]]
            if d.uses >= REUSE_CAP:
                i += 1
                if all(p.uses >= REUSE_CAP for p in pool):
                    print(f"[warn] 类别 {cname} 供体复用全部封顶，配额未满足（差 {n}）")
                    break
                continue
            d.uses += 1
            plan.append(d)
            n -= 1
            i += 1
    rng.shuffle(plan)
    return plan


def find_spot(tile, quads, pw, ph, occupied, rng):
    """在 tile 上找一个合法落点（返回左上角坐标），失败返回 None。"""
    H, W = tile.shape[:2]
    if pw > W - 2 * MIN_EDGE or ph > H - 2 * MIN_EDGE:
        return None
    boxes = []
    for _, pts in quads:
        boxes.append((pts[:, 0].min() - BOX_MARGIN, pts[:, 1].min() - BOX_MARGIN,
                      pts[:, 0].max() + BOX_MARGIN, pts[:, 1].max() + BOX_MARGIN))
    for _ in range(TRY_CANDIDATES):
        x0 = int(rng.integers(MIN_EDGE, W - MIN_EDGE - pw + 1))
        y0 = int(rng.integers(MIN_EDGE, H - MIN_EDGE - ph + 1))
        xa, ya, xb, yb = x0, y0, x0 + pw, y0 + ph
        if any(not (xb < b[0] or xa > b[2] or yb < b[1] or ya > b[3]) for b in boxes):
            continue
        if any(not (xb < o[0] or xa > o[2] or yb < o[1] or ya > o[3]) for o in occupied):
            continue
        if float((tile[ya:yb, xa:xb] > BLANK_THRESH).mean()) < BLANK_RATIO:
            continue
        return x0, y0
    return None


def paste(tile, donor, k, x0, y0):
    """旋转供体并按羽化掩膜贴到 (x0,y0)；返回实例在 tile 坐标系的四角。"""
    patch = np.rot90(donor.patch, k).copy()
    mask = np.rot90(donor.mask, k).copy()
    corners = rot90_points(donor.corners.astype(np.float64), k,
                           donor.patch.shape[1], donor.patch.shape[0]) + (x0, y0)
    ph, pw = patch.shape[:2]
    region = tile[y0:y0 + ph, x0:x0 + pw]
    # 亮度增益匹配（贴图区 vs 宿主区均值），限制在 ±15% 内防过矫正
    sel = mask > 0
    gain = float(np.clip(region[sel].mean() / max(patch[sel].mean(), 1e-3), 0.85, 1.15))
    patch = np.clip(patch.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    alpha = (cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0)[..., None]
    tile[y0:y0 + ph, x0:x0 + pw] = (alpha * patch + (1 - alpha) * region).astype(np.uint8)
    return corners


def degrade(img: np.ndarray, rng) -> np.ndarray:
    """光度退化链：随机取 1-2 项，只动光度不动几何。"""
    out = img
    for op in rng.choice(6, size=int(rng.integers(1, 3)), replace=False):
        if op == 0:  # JPEG 压缩
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 71))])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        elif op == 1:  # 高斯模糊
            out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.5, 1.2)))
        elif op == 2:  # 高斯噪声
            out = np.clip(out.astype(np.float32)
                          + rng.normal(0, float(rng.uniform(4, 12)), out.shape), 0, 255).astype(np.uint8)
        elif op == 3:  # 亮度/对比度
            out = np.clip(out.astype(np.float32) * float(rng.uniform(0.85, 1.15))
                          + float(rng.uniform(-20, 20)), 0, 255).astype(np.uint8)
        elif op == 4:  # gamma
            lut = np.clip(((np.arange(256) / 255.0) ** float(rng.uniform(0.8, 1.25))) * 255,
                          0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut)
        else:  # 扫描暗角
            H, W = out.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
            shade = 1 - 0.25 * np.clip(d - 0.55, 0, 1) ** 2
            out = np.clip(out.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
    return out


def draw_quads(img, quads):
    for cls, pts in quads:
        cv2.polylines(img, [np.round(pts).astype(np.int32)], True, PALETTE[cls % len(PALETTE)], 2)
    return img


def main() -> None:
    args = parse_args()
    ds = ROOT / "数据集" / args.name
    img_dir, lbl_dir = ds / "images" / "train", ds / "labels" / "train"
    assert ds.exists() and img_dir.exists(), f"先跑 step2_build_dataset.py --name {args.name}"
    split = json.loads((ds / "split.json").read_text(encoding="utf-8"))
    train_pages = sorted(split["train"])
    id2name = load_names(ROOT / "数据集" / "标注原始图" / "labels.txt")
    cls_id = {n: i for i, n in id2name.items()}

    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)

    needed = dict(TARGETS)
    n_degrade = DEGRADE_N
    if args.smoke:
        needed = {k: max(2, v // 10) for k, v in needed.items()}
        n_degrade = 10

    # 清理本脚本旧产物（可复跑）
    removed = 0
    for d_ in (img_dir, lbl_dir):
        for f in list(d_.glob("*__cp*.*")) + list(d_.glob("*__dg*.*")):
            f.unlink()
            removed += 1

    # 供体实例
    gold_by_page = defaultdict(list)
    with open(ROOT / "数据集" / "标注黄金层" / "golden_summary.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            gold_by_page[r["file"]].append(r)
    print(f"供体裁取中（train 页 {len(train_pages)} 张，配额 {sum(needed.values())} 实例）…")
    donors = extract_donors(train_pages, cls_id, needed, gold_by_page)
    plan = plan_instances(donors, needed, rng)
    print(f"供体就绪：{ {k: len(v) for k, v in sorted(donors.items())} }，贴图任务 {len(plan)} 个")

    # 宿主 tile：全部尺度家族的基础 tile（不含 __r 派生与合成产物；家族从 __ 后第 1 段识别）
    tiles = sorted(p for p in img_dir.glob("*.png")
                   if "__r" not in p.stem and "__cp" not in p.stem and "__dg" not in p.stem)
    neg, pos = [], []
    for p in tiles:
        lbl = lbl_dir / (p.stem + ".txt")
        (neg if not (lbl.exists() and lbl.read_text(encoding="utf-8").strip()) else pos).append(p)
    py_rng.shuffle(neg)
    py_rng.shuffle(pos)
    fam_of = lambda stem: (lambda tok: "native" if tok.startswith("t") else tok)(
        stem.split("__")[1] if "__" in stem else "native")
    fam_hist = Counter(fam_of(p.stem) for p in tiles)
    print(f"宿主候选：基础 tile {len(tiles)}（负 {len(neg)} / 正 {len(pos)}），"
          f"按家族 {dict(sorted(fam_hist.items()))}")

    page_dims = {p.stem: png_size(p) for p in sorted((ROOT / "数据集" / "标注原始图").glob("*.png"))}
    scale_memo: dict = {}

    TILE = 1280
    pasted: Counter = Counter()
    pasted_fam: Counter = Counter()
    host_load: Counter = Counter()
    cache: dict[str, tuple[Path, np.ndarray, list, list]] = {}  # stem → (path, img, quads, occ)

    def flush(stem: str):
        if host_load[stem] == 0:  # 载入了但一个都没贴上（落点全失败）：丢弃，不落盘
            cache.pop(stem, None)
            return
        path, img, quads, _ = cache.pop(stem)
        if args.dry_run:
            return
        suffix = f"__cp{host_load[stem] - 1}"
        imwrite_unicode(img_dir / f"{path.stem}{suffix}.png", img)
        write_gt(lbl_dir / f"{path.stem}{suffix}.txt", quads, TILE)

    qi = 0
    fail = 0
    for d in plan:
        pool = neg if py_rng.random() < NEG_FRAC else pos
        placed = False
        for _ in range(TRY_HOSTS):
            if not pool:
                break
            host = pool[qi % len(pool)]
            qi += 1
            if host_load[host.stem] >= MAX_PER_TILE:
                if host.stem in cache:
                    flush(host.stem)
                continue
            if host.stem not in cache:
                img = imread_unicode(host)
                if img is None:
                    continue
                cache[host.stem] = (host, img, read_gt_quads(lbl_dir / (host.stem + ".txt"), TILE), [])
            _, img, quads, occ = cache[host.stem]
            g = family_gain(host.stem, page_dims)
            dd = scaled_donor(d, g, scale_memo)  # v4：供体随宿主尺度家族等比缩放，同族才贴
            k = int(rng.integers(0, 4))
            pw, ph = dd.patch.shape[1], dd.patch.shape[0]
            if k % 2:
                pw, ph = ph, pw
            spot = find_spot(img, quads, pw, ph, occ, rng)
            if spot is None:
                continue
            x0, y0 = spot
            corners = paste(img, dd, k, x0, y0)
            quads.append((d.cls, corners))
            occ.append((x0, y0, x0 + pw, y0 + ph))
            host_load[host.stem] += 1
            pasted[id2name[d.cls]] += 1
            pasted_fam[fam_of(host.stem)] += 1
            if host_load[host.stem] >= MAX_PER_TILE:
                flush(host.stem)
            placed = True
            break
        if not placed:
            fail += 1
    for stem in list(cache):
        flush(stem)
    print(f"copy-paste 完成：贴 {sum(pasted.values())} 实例 → {sum(host_load.values())} 个宿主位"
          f"（失败 {fail} 个）")

    # 退化副本
    dg_done = 0
    if not args.dry_run:
        for i, p in enumerate(py_rng.sample(pos, min(n_degrade, len(pos)))):
            img = imread_unicode(p)
            if img is None:
                continue
            imwrite_unicode(img_dir / f"{p.stem}__dg{i}.png", degrade(img, rng))
            shutil.copyfile(lbl_dir / (p.stem + ".txt"), lbl_dir / f"{p.stem}__dg{i}.txt")
            dg_done += 1
    print(f"退化副本：{dg_done} 张" + ("（dry-run）" if args.dry_run else ""))

    # QC 样例
    qc_dir = ds / "合成样例"
    qc_dir.mkdir(exist_ok=True)
    for f in qc_dir.glob("*.png"):
        f.unlink()
    for f in sorted(img_dir.glob("*__cp*.png"))[:8] + sorted(img_dir.glob("*__dg*.png"))[:4]:
        img = imread_unicode(f)
        quads = read_gt_quads(lbl_dir / (f.stem + ".txt"), TILE)
        imwrite_unicode(qc_dir / f.name, draw_quads(img, quads))

    # 报告
    L = [f"# {args.name} 合成扩充报告（第三步）\n",
         f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ "
         f"脚本：`scripts/step3_synthesize.py --name {args.name}`（种子 {args.seed}，可复跑）\n"]
    L.append("## 配额与实际\n\n| 类别 | 配额 | 实际贴入 |\n|---|---|---|")
    for cname, n in needed.items():
        L.append(f"| {cname} | {n} | {pasted.get(cname, 0)} |")
    L.append(f"\n- 宿主 tile：{len(host_load)} 个（贴入位 {sum(host_load.values())}，上限 2 位/个），"
             f"按尺度家族 {dict(sorted(pasted_fam.items()))}")
    L.append(f"- 贴图失败（无合法落点）：{fail} 个")
    L.append(f"- 退化副本：{dg_done} 张（正 tile 光度退化，标签不变；宿主池含全部尺度家族）")
    L.append(f"- 复跑清理旧产物：{removed} 个文件")
    L.append("\n约定：合成只进 train；val/scaleval/test 全真实零合成；"
             "v4 起供体随宿主尺度家族等比缩放（同族才贴）；step2 --force 重建后须重跑本脚本。")
    if not args.dry_run:
        (ROOT / "数据集" / f"{args.name}合成报告.md").write_text("\n".join(L), encoding="utf-8")
    print(f"完成。QC 样例：{qc_dir}")


if __name__ == "__main__":
    main()
