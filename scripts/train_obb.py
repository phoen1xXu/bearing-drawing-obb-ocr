"""YOLO11s-OBB 通用训练脚本（版本参数化，v2 起用）——本地 RTX 4060 Laptop 8G。

用法（.envs/det 环境）：
  v2 训练（热启动：--init auto 自动取上一版权重 best.pt）：
      .envs\\det\\python.exe scripts\\train_obb.py --name v2
  强制 COCO 从头训：  ... --name v2 --init yolo11s-obb.pt
  指定起点权重：      ... --name v2 --init "训练输出\\v1_s_1280\\weights\\best.pt"
  断点续训（超参自动沿用 checkpoint，其余参数全部忽略）：
      ... --name v2 --resume "训练输出\\v2_s_1280\\weights\\last.pt"
  冒烟测试（先跑通流程，用别名目录免得占正式名）：
      ... --name v2_smoke --fraction 0.1 --epochs 2
  开跑前自检（不训练，只核对 GPU / 数据 / 起点权重 / 输出目录）：
      ... --name v2 --check-only

版本约定：
- data = 数据集/<name>/data.yaml（step2_build_dataset.py --name <name> 的产物）
- 输出 = 训练输出/<name>_s_1280/（weights、results.csv、plots、训练结束自动跑 test 评估）
- 热启动策略（2026-09-04 商定）：--init auto 时取 训练输出 下其他版本最新的 best.pt；
  骨干/回归分支全继承、仅分类末层随类别数重建，lr0 保持 0.01 不降（分类头从头学）
- 退出判据：第 30 轮 mAP50 仍 < 0.90 → 停训，改 --init yolo11s-obb.pt 从头训

results.csv 写入防护（2026-09-04 WPS 占用导致卡退的事故）：
  若训练中 results.csv 被外部程序（WPS/Excel）占用，不再崩溃：该轮起自动转写
  results_<时间戳>.csv 并生成同名"_写入中断说明.txt"；主文件恢复可写后自动切回；
  训练正常结束时自动把备份中缺失的轮次合并回 results.csv。
  想看进度请看 训练监控_*.png 或复制一份 csv 再打开，别直接用 WPS 开着不动。

默认配置依据：
- imgsz=1280：与 tile 原生分辨率 1:1，训练无额外缩放（§3.7 尺度锚点，禁止再小——小目标会掉）
- batch=4：8G 显存实测值（2026-09-03），OOM 降 2；加大显存可升
- degrees=7.5：整页小角度增强按技术文档 ±5–10° 上限；大角度旋转已由数据集的 90° 派生覆盖
- patience=30 + cos_lr：早停防过拟合；cache 不开（2100+ 张 1280² 全缓存要 ~12GB 内存）
- 输出目录已存在则拒绝开跑（防 ultralytics 自动改名成 v2_s_12802）；续训一律走 --resume
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "训练输出"
WEIGHTS_DIR = ROOT / "weights"
COCO_MODEL = "yolo11s-obb.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练 YOLO11s-OBB（版本参数化）")
    p.add_argument("--name", required=True, help="数据集版本名（如 v2）→ 数据集/v2 + 训练输出/v2_s_1280")
    p.add_argument("--init", default="auto",
                   help="起点权重：auto(默认,自动取上一版 best.pt)｜yolo11s-obb.pt｜任意 .pt 路径")
    p.add_argument("--resume", default=None, help="续训：指向 weights/last.pt，忽略其余超参")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=4, help="8G 显存实测安全值 4，OOM 降 2")
    p.add_argument("--imgsz", type=int, default=1280, help="必须与 tile 同尺寸，别改小")
    p.add_argument("--workers", type=int, default=4, help="Windows 数据加载进程数")
    p.add_argument("--fraction", type=float, default=1.0, help="只用训练集的比例（冒烟测试用，如 0.1）")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--check-only", action="store_true", help="只打印开跑前的核对信息，不训练")
    return p.parse_args()


def data_yaml(name: str) -> Path:
    return ROOT / "数据集" / name / "data.yaml"


def run_dir(name: str) -> Path:
    return RUNS_DIR / f"{name}_s_1280"


def resolve_model(name_or_path: str) -> str:
    """权重统一收进 weights/，避免散落在运行目录。"""
    p = Path(name_or_path)
    if p.exists():  # 本地已有
        return str(p)
    WEIGHTS_DIR.mkdir(exist_ok=True)
    target = WEIGHTS_DIR / p.name
    if target.exists():
        return str(target)
    from ultralytics import YOLO
    tmp = YOLO(p.name)  # 触发官方下载到当前目录
    src = Path(p.name)
    if src.exists():
        shutil.move(str(src), str(target))
    return str(target) if target.exists() else str(src)


def auto_init(name: str) -> str:
    """热启动：取其他版本 run 里 mtime 最新的 best.pt；没有就回落 COCO 预训练。"""
    cands = [p for p in sorted(RUNS_DIR.glob("*_s_1280/weights/best.pt"))
             if "_smoke" not in p.parent.parent.name  # 冒烟目录（2轮过流程）不算"上一版"
             and p.parent.parent != run_dir(name)]
    if not cands:
        return COCO_MODEL
    latest = max(cands, key=lambda p: p.stat().st_mtime)
    print(f"[热启动] auto → 取上一版 {latest.parent.parent.name} 的 best.pt"
          f"（如需 COCO 从头训：--init {COCO_MODEL}）")
    return str(latest)


def harden_results_csv() -> None:
    """把 BaseTrainer.save_metrics 换成防占用版本：主 CSV 写不进时转写备份并备注，不崩训练。"""
    import time as _time
    from datetime import datetime

    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils import LOGGER

    def save_metrics(self, metrics):
        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 2  # epoch, time + 指标列
        t = _time.time() - self.train_time_start
        header = ("%s," * n % ("epoch", "time", *keys)).rstrip(",") + "\n"
        row = ("%.6g," * n % (self.epoch + 1, t, *vals)).rstrip(",") + "\n"
        try:
            need_header = not self.csv.exists()  # 先判后开：open("a") 会创建文件
            with open(self.csv, "a", encoding="utf-8") as f:
                f.write((header if need_header else "") + row)
        except OSError as e:  # 被占用：切换/续写时间戳备份
            fb = getattr(self, "_csv_fallback", None)
            if fb is None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                fb = self._csv_fallback = self.csv.with_name(f"results_{stamp}.csv")
                self.csv.with_name(f"results_{stamp}_写入中断说明.txt").write_text(
                    f"{stamp} 起 results.csv 写入失败（{e.__class__.__name__}），"
                    "多为被 WPS/Excel 等程序打开占用。\n"
                    f"此后的数据在主文件恢复可写前转写入 {fb.name}；"
                    "训练正常结束时本脚本会自动把缺失轮次合并回 results.csv。\n",
                    encoding="utf-8")
                LOGGER.warning(f"[写入防护] results.csv 被占用（{e}），转写至 {fb.name}；"
                               "主文件恢复可写后自动切回。关闭 WPS/Excel 即可恢复。")
            try:
                need_header = not fb.exists()
                with open(fb, "a", encoding="utf-8") as f:
                    f.write((header if need_header else "") + row)
            except OSError:
                LOGGER.warning("[写入防护] 备份 CSV 也写不进，本行指标丢弃（不影响训练本身）")
        else:
            if getattr(self, "_csv_fallback", None) is not None:
                LOGGER.info("[写入防护] results.csv 恢复可写，续写主文件；"
                            f"被占用期间的缺失行见 {self._csv_fallback.name}，训练结束自动合并")
                self._csv_fallback = None

    BaseTrainer.save_metrics = save_metrics


def warn_if_results_locked(save_dir: Path) -> None:
    p = save_dir / "results.csv"
    if p.exists():
        try:
            with open(p, "a"):
                pass
        except OSError:
            print(f"[写入防护] {p} 当前被其他程序占用（WPS/Excel？），请尽快关闭，"
                  "否则新指标会转写进备份 CSV。")


def merge_results_backups(save_dir: Path) -> None:
    """训练结束：把 results_<时间戳>.csv 里主文件缺失的轮次合并回 results.csv。"""
    import csv as _csv

    main_csv = save_dir / "results.csv"
    backups = [b for b in sorted(save_dir.glob("results_2*.csv")) if "已合并" not in b.name]
    if not backups or not main_csv.exists():
        return
    try:
        with open(main_csv, encoding="utf-8") as f:
            have = {int(float(r["epoch"])) for r in _csv.DictReader(f) if r.get("epoch")}
    except OSError:
        print(f"[写入防护] {main_csv} 仍被占用，暂不合并；关闭占用程序后重新处理")
        return
    for b in backups:
        with open(b, encoding="utf-8") as f:
            rows = list(_csv.reader(f))
        new = [r for r in rows[1:] if r and int(float(r[0])) not in have]
        if not new:
            continue
        try:
            with open(main_csv, "a", encoding="utf-8") as f:
                _csv.writer(f, lineterminator="\n").writerows(new)
        except OSError:
            print(f"[写入防护] results.csv 仍被占用，{b.name} 未合并")
            return
        have |= {int(float(r[0])) for r in new}
        b.rename(b.with_name(f"{b.stem}_已合并.csv"))
        note = b.with_name(f"{b.stem}_写入中断说明.txt")
        if note.exists():
            note.write_text(note.read_text(encoding="utf-8")
                            + f"\n已把 {len(new)} 行合并回 results.csv。\n", encoding="utf-8")
        print(f"[写入防护] 已从 {b.name} 补回 {len(new)} 行到 results.csv")


def main() -> None:
    args = parse_args()

    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA 不可用：检查显卡驱动 / 是否装成 CPU 版 torch。为防长时间空跑，拒绝 CPU 训练。"
    gpu = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {gpu} ｜ 显存 {total / 2**30:.1f} GB（空闲 {free / 2**30:.1f} GB）")

    harden_results_csv()  # results.csv 被占用时不再崩训练

    if args.resume:  # ---- 断点续训：其余超参由 checkpoint 自带，全部忽略 ----
        last = Path(args.resume)
        assert last.exists(), f"找不到 {last}"
        warn_if_results_locked(last.parent.parent)
        print(f"[续训] {last}")
        YOLO(str(last)).train(resume=True)
        merge_results_backups(last.parent.parent)
        return

    # ---- 全新训练 ----
    data = data_yaml(args.name)
    assert data.exists(), f"找不到 {data}（先跑 step2_build_dataset.py --name {args.name}）"
    sdir = run_dir(args.name)
    if sdir.exists():
        sys.exit(f"{sdir} 已存在，拒绝开跑（防 ultralytics 改名成 {args.name}_s_12802）。\n"
                 f"  断点续训 → --resume \"{sdir / 'weights' / 'last.pt'}\"\n"
                 f"  确要重训 → 先把旧目录改名或删掉")
    init = resolve_model(auto_init(args.name) if args.init == "auto" else args.init)
    assert Path(init).exists(), f"起点权重不存在：{init}"

    print(f"数据集：{data}")
    print(f"起点权重：{init}")
    if args.check_only:
        print("[自检] 通过，未训练。")
        return

    warn_if_results_locked(sdir)
    model = YOLO(init)
    model.train(
        data=str(data),
        task="obb",
        imgsz=args.imgsz,      # 与 tile 原生分辨率 1:1
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        fraction=args.fraction,
        degrees=7.5,           # 其余增强（mosaic/scale/fliplr/hsv）用 ultralytics 默认
        patience=args.patience,
        cos_lr=True,
        seed=0,
        device=0,
        project=str(RUNS_DIR),
        name=sdir.name,
        save_period=25,
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\n训练完成，best 权重：{best}")
    merge_results_backups(Path(model.trainer.save_dir))

    print("\n=== 测试集评估（训练全程未参与） ===")
    metrics = YOLO(str(best)).val(data=str(data), split="test", imgsz=args.imgsz, device=0)
    print(metrics.results_dict)


if __name__ == "__main__":
    sys.exit(main())
