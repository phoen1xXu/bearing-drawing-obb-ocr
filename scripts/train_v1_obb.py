"""YOLOv11s-OBB 训练脚本——v1 数据集（本地 RTX 4060 Laptop 8G）。

用法：
  训练：  E:\\ClaudeFlies\\yoloOBB_OCR_qwenvl\\.envs\\det\\python.exe scripts\\train_v1_obb.py
  自定义：... train_v1_obb.py --epochs 150 --batch 4
  断点续训：... train_v1_obb.py --resume "训练输出\\v1_s_1280\\weights\\last.pt"

默认配置依据：
- imgsz=1280：与 tile 原生分辨率 1:1，训练无额外缩放（§3.7 尺度锚点，禁止再小——小目标会掉）
- batch=6：8G 显存 + AMP 下的安全值，OOM 就降 4/2；加大显存可升 8~12
- degrees=7.5：整页小角度增强按技术文档 ±5–10° 上限；大角度旋转已由数据集的 90° 派生覆盖
- patience=30 + cos_lr：100 轮内早停防过拟合（真实样本仅 445 框，其余为派生/背景）
- 测试集评估在训练结束后自动跑一次（split=test，训练全程只碰 val，不泄漏）

产出：训练输出/<name>/weights/{best,last}.pt、results.csv、PR 曲线等 plots，
以及控制台打印的 test 集指标（mAP50、mAP50-95，按三类别分列）。
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "数据集" / "v1" / "data.yaml"
WEIGHTS_DIR = ROOT / "weights"
RUNS_DIR = ROOT / "训练输出"

DEFAULT_MODEL = "yolo11s-obb.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练 YOLOv11s-OBB（v1 数据集）")
    p.add_argument("--model", default=DEFAULT_MODEL, help="起点权重：名称(自动下载)或本地 .pt 路径")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=6, help="8G 显存建议 4~8，OOM 降 4/2")
    p.add_argument("--workers", type=int, default=4, help="Windows 数据加载进程数")
    p.add_argument("--name", default="v1_s_1280", help="本次训练输出子目录名")
    p.add_argument("--fraction", type=float, default=1.0, help="只用训练集的比例（冒烟测试用，如 0.1）")
    p.add_argument("--resume", default=None, help="续训：指向某次训练 weights/last.pt，忽略其余超参")
    p.add_argument("--patience", type=int, default=30)
    return p.parse_args()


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


def main() -> None:
    args = parse_args()

    import torch
    from ultralytics import YOLO

    assert DATA.exists(), f"找不到数据集配置 {DATA}（先跑 step2_build_dataset_v1.py）"
    assert torch.cuda.is_available(), "CUDA 不可用：检查显卡驱动 / 是否装成 CPU 版 torch。为防长时间空跑，拒绝 CPU 训练。"
    name = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {name} ｜ 显存 {total / 2**30:.1f} GB（空闲 {free / 2**30:.1f} GB）")

    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        return

    weights = resolve_model(args.model)
    print(f"起点权重：{weights}")
    print(f"数据集：{DATA}")

    model = YOLO(weights)
    model.train(
        data=str(DATA),
        task="obb",
        imgsz=1280,            # 与 tile 原生分辨率 1:1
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
        name=args.name,
        save_period=25,
        # cache 默认 False：2100+ 张 1280² 全缓存要 ~12GB 内存，别开
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\n训练完成，best 权重：{best}")

    print("\n=== 测试集评估（训练全程未参与） ===")
    metrics = YOLO(str(best)).val(data=str(DATA), split="test", imgsz=1280, device=0)
    print(metrics.results_dict)


if __name__ == "__main__":
    sys.exit(main())
