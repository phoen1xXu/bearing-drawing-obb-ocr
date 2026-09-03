"""v1 模型推理与测试集评估——加载训练产出的 best.pt 看检测效果。

用法（.envs/det 环境）：
  看图：  .envs\det\python.exe scripts\predict_v1.py --max-imgs 20
  指定源：.envs\det\python.exe scripts\predict_v1.py --source 数据集\v1\images\val --max-imgs 10
  评估：  .envs\det\python.exe scripts\predict_v1.py --val

默认加载 训练输出\v1_s_1280\weights\best.pt；看图结果存 训练输出\predict_v1\<时间戳>\。
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "数据集" / "v1" / "data.yaml"
RUNS_DIR = ROOT / "训练输出"

DEFAULT_WEIGHTS = RUNS_DIR / "v1_s_1280" / "weights" / "best.pt"
DEFAULT_SOURCE = ROOT / "数据集" / "v1" / "images" / "test"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v1 best.pt 推理看图 / 测试集评估")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="默认 v1_s_1280 的 best.pt")
    p.add_argument("--source", default=str(DEFAULT_SOURCE), help="看图的图片目录")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max-imgs", type=int, default=0, help="只推理前 N 张（0=全部），快速目检用")
    p.add_argument("--val", action="store_true", help="跑测试集评估（split=test），忽略 --source/--max-imgs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    assert weights.exists(), f"找不到权重 {weights}（先训练，或用 --weights 指向其他 .pt）"

    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA 不可用：检查 PyCharm 是否选了 det 环境的解释器。"
    model = YOLO(str(weights))

    if args.val:
        assert DATA.exists(), f"找不到 {DATA}（先跑 step2_build_dataset_v1.py）"
        metrics = model.val(data=str(DATA), split="test", imgsz=1280, device=0)
        print("\n=== 测试集评估 ===")
        print(f"指标：{metrics.results_dict}")
        print(f"PR 曲线等图存于：{metrics.save_dir}")
        return

    src = Path(args.source)
    assert src.exists(), f"找不到图片目录 {src}"
    imgs = sorted([*src.glob("*.png"), *src.glob("*.jpg"), *src.glob("*.jpeg")])
    if args.max_imgs > 0:
        imgs = imgs[: args.max_imgs]
    assert imgs, f"{src} 下没有图片"
    print(f"权重：{weights.name} ｜ 待推理 {len(imgs)} 张（conf>={args.conf}）")

    out = RUNS_DIR / "predict_v1" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    for i, img in enumerate(imgs, 1):
        r = model.predict(str(img), conf=args.conf, imgsz=1280, device=0, verbose=False)[0]
        cv2.imwrite(str(out / img.name), r.plot())  # r.plot()=画好 OBB 的 BGR 图
        n = len(r.obb.cls) if r.obb is not None else 0
        print(f"[{i}/{len(imgs)}] {img.name}: {n} 框")
    print(f"\n完成，标注图已存：{out}")


if __name__ == "__main__":
    sys.exit(main())
