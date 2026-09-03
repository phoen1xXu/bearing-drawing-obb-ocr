"""POC 训练脚本：YOLOv11s-OBB @ 数据集/v1，本地 RTX 4060 Laptop 8G。

用法（det 环境）：
  E:\\ClaudeFlies\\yoloOBB_OCR_qwenvl\\.envs\\det\\python.exe scripts\\train_yolo_obb.py                # 正式训练
  E:\\ClaudeFlies\\yoloOBB_OCR_qwenvl\\.envs\\det\\python.exe scripts\\train_yolo_obb.py --smoke        # 冒烟：1 epoch + 2% 数据，验证 GPU 生效
  E:\\ClaudeFlies\\yoloOBB_OCR_qwenvl\\.envs\\det\\python.exe scripts\\train_yolo_obb.py --resume runs\\v1\\base\\weights\\last.pt

观测 GPU 用 nvidia-smi：另开终端 `nvidia-smi -l 2` 看 GPU-Util 与显存。
任务管理器默认看独显恒 0：它默认显示 GPU 0（核显）的 3D 引擎图；CUDA 训练负载
在独显的 "Cuda" 引擎上——性能页选中 "NVIDIA GeForce RTX 4060..." 再把一张图的下拉
从 3D 切成 Cuda 才看得到。核显那条波动曲线是桌面合成/内屏输出（笔记本走核显显示），
与训练无关。

本机（4060 Laptop 8G）实测约束：
- batch=8 @imgsz1280 会 OOM，默认 4（显存富余后可试 8，ultralytics OOM 时也会自动减半重试）
- workers 默认 0：Windows 下 worker 子进程要映射 2GB+ 的 torch/CUDA DLL，
  本机页面文件偏小时报 WinError 1455「页面文件太小」直接崩。若要开 workers=2~4，
  先把虚拟内存调大（系统属性→高级→性能设置→高级→虚拟内存，设系统管理大小或
  16384~32768MB，重启生效）。workers=0 由主进程读数据，训练速度略降但稳定。
- 训练启动阶段（扫数据集/建缓存/加载权重）纯 CPU，GPU 0% 是正常的，持续数分钟。

预计速度（冒烟实测：batch4 时 GPU_mem 4.26G、训练 1.9s/it、推理 24ms/图）：
约 15~20 分钟/epoch（2528 图 + 413 验证），100 epoch 约一天；建议先跑 30~50 epoch 看 mAP 趋势。
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "数据集" / "v1" / "data.yaml"
PROJECT = ROOT / "runs" / "v1"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="yolo11s-obb.pt", help="起点权重；首次运行自动下载到当前目录")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4, help="8G 显存 @1280 实测 4 稳；显存富余可试 8")
    ap.add_argument("--imgsz", type=int, default=1280, help="与 tile 原生分辨率 1:1，勿改小")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0, help="0=主进程读数据(稳)；开 2~4 需先调大页面文件")
    ap.add_argument("--fraction", type=float, default=None, help="只用 train 集的该比例")
    ap.add_argument("--name", default="base")
    ap.add_argument("--resume", default=None, help="传 last.pt 路径续训")
    ap.add_argument("--smoke", action="store_true", help="1 epoch + 2%% 数据 + 独立 run 名，验证链路与 GPU")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ok = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if ok else "无"
    print(f"[环境] torch={torch.__version__}  CUDA可用={ok}  GPU={gpu}")
    if not ok:
        raise SystemExit("torch 检测不到 CUDA，训练会掉到 CPU。先确认装的是 cu1xx 轮子再跑。")

    if args.smoke:
        args.epochs = 1
        args.fraction = 0.02
        args.name = "smoke"

    kw = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(PROJECT),
        name=args.name,
        seed=0,
    )
    if args.fraction is not None:
        kw["fraction"] = args.fraction

    if args.resume:
        model = YOLO(args.resume)
        kw["resume"] = True
    else:
        model = YOLO(args.model)
    model.train(**kw)


if __name__ == "__main__":
    main()
