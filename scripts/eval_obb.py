"""通用评估脚本（版本参数化）——训练产出的 best/last.pt 跑指标评估 + 推理看图。

用法（.envs/det 环境）：
  测试集评估（默认，出逐类 AP / PR 曲线 / 混淆矩阵）：
      .envs\\det\\python.exe scripts\\eval_obb.py --name v2
  验证集评估：      ... --name v2 --split val
  推理看图：        ... --name v2 --viz --max-imgs 20
  指定目录看图：    ... --name v2 --viz --source 数据集\\标注原始图 --max-imgs 5 --conf 0.4
  指定权重：        ... --name v2 --weights last   （或 --weights "任意.pt 路径"）

产出（都在 训练输出/<name>_s_1280/ 下）：
  评估_<split>_<时间戳>/   ultralytics plots（PR 曲线、混淆矩阵、样例预测）+ 评估报告.md
  预测样例_<时间戳>/       画好 OBB 的图片（--viz 模式）

评估口径与训练一致（imgsz=1280）；训练全程只碰 val，test 只在评估时用，不泄漏。
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "训练输出"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="评估 YOLO11s-OBB（版本参数化）")
    p.add_argument("--name", required=True, help="版本名（如 v2）→ 数据集/v2 + 训练输出/v2_s_1280")
    p.add_argument("--weights", default="best", help="best｜last｜任意 .pt 路径（默认 best）")
    p.add_argument("--split", choices=["test", "val"], default="test", help="评估哪个 split（默认 test）")
    p.add_argument("--viz", action="store_true", help="推理看图模式（默认是指标评估模式）")
    p.add_argument("--source", default=None, help="看图的图片目录（缺省=数据集/<name>/images/test）")
    p.add_argument("--data", default="", help="覆盖 data.yaml（相对项目根，如 数据集/v4/data_scaleval.yaml 尺度档评测）")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max-imgs", type=int, default=20, help="看图模式只推理前 N 张（0=全部）")
    return p.parse_args()


def resolve_weights(run_dir: Path, w: str) -> Path:
    p = Path(w)
    if p.suffix == ".pt":  # 当作路径
        return p
    return run_dir / "weights" / f"{w}.pt"


def per_class_table(metrics, names: dict) -> list | None:
    """[(类名, P%, R%, AP50%, AP50-95%)]；取不到逐类指标时返回 None。"""
    import numpy as np
    try:
        b = metrics.box
        idx = [int(i) for i in np.atleast_1d(b.ap_class_index)]
        p, r, ap50, ap = (np.atleast_1d(getattr(b, k)) for k in ("p", "r", "ap50", "ap"))
        if not (len(p) == len(r) == len(ap50) == len(ap) == len(idx)):
            return None
        return [(names[c], float(p[i]) * 100, float(r[i]) * 100,
                 float(ap50[i]) * 100, float(ap[i]) * 100) for i, c in enumerate(idx)]
    except Exception:
        return None


def write_eval_report(run_dir: Path, split: str, weights: Path, metrics, names: dict, out_dir: Path) -> Path:
    rd = metrics.results_dict
    L = [f"# {run_dir.name} 评估报告（{split}）\n",
         f"> 时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 权重：`{weights.name}` ｜ "
         f"imgsz=1280 ｜ 脚本：`scripts/eval_obb.py --name {run_dir.name.replace('_s_1280', '')} --split {split}`\n"]
    L.append("## 总体\n")
    L.append("| 指标 | 值 |")
    L.append("|---|---|")
    for k, v in rd.items():
        L.append(f"| {k} | {v:.5f} |" if isinstance(v, (int, float)) else f"| {k} | {v} |")
    tbl = per_class_table(metrics, names)
    if tbl:
        L.append("\n## 逐类\n")
        L.append("| 类别 | P % | R % | AP50 % | AP50-95 % |")
        L.append("|---|---|---|---|---|")
        for row in tbl:
            L.append("| " + " | ".join([row[0], *[f"{v:.2f}" for v in row[1:]]]) + " |")
    else:
        L.append("\n（该 ultralytics 版本取不到逐类指标数组，详见控制台输出与 plots）\n")
    L.append(f"\nPR 曲线 / 混淆矩阵等图：`{out_dir}`\n")
    report = run_dir / f"评估报告_{split}.md"
    report.write_text("\n".join(L), encoding="utf-8")
    return report


def main() -> None:
    args = parse_args()
    run_dir = RUNS_DIR / f"{args.name}_s_1280"
    data = Path(args.data)
    if args.data and not data.is_absolute():
        data = ROOT / data
    if not args.data:
        data = ROOT / "数据集" / args.name / "data.yaml"
    tag = f"scaleval_{args.split}" if args.data else args.split  # 报告/输出目录用，防覆盖原生 val 报告
    weights = resolve_weights(run_dir, args.weights)
    assert weights.exists(), f"找不到权重 {weights}（先训练，或用 --weights 指向 .pt 路径）"
    assert data.exists(), f"找不到 {data}（先跑 step2_build_dataset.py --name {args.name}）"

    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA 不可用：检查显卡驱动 / 是否装成 CPU 版 torch。"
    model = YOLO(str(weights))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if not args.viz:  # ---- 指标评估 ----
        metrics = model.val(data=str(data), split=args.split, imgsz=1280, device=0,
                            plots=True, project=str(run_dir), name=f"评估_{tag}_{ts}")
        out_dir = Path(metrics.save_dir)
        print(f"\n=== {tag} 评估（{weights.name}） ===")
        print(f"总体：{metrics.results_dict}")
        tbl = per_class_table(metrics, model.names)
        if tbl:
            print("逐类：")
            for nm, p, r, a50, a in tbl:
                print(f"  {nm}: P={p:.2f} R={r:.2f} AP50={a50:.2f} AP50-95={a:.2f}")
        report = write_eval_report(run_dir, tag, weights, metrics, model.names, out_dir)
        print(f"图与曲线：{out_dir}\n报告：{report}")
        return

    # ---- 推理看图 ----
    src = Path(args.source) if args.source else ROOT / "数据集" / args.name / "images" / args.split
    assert src.exists(), f"找不到图片目录 {src}"
    imgs = sorted([*src.glob("*.png"), *src.glob("*.jpg"), *src.glob("*.jpeg")])
    if args.max_imgs > 0:
        imgs = imgs[: args.max_imgs]
    assert imgs, f"{src} 下没有图片"
    print(f"权重：{weights.name} ｜ 待推理 {len(imgs)} 张（conf>={args.conf}）")

    out = run_dir / f"预测样例_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs, 1):
        r = model.predict(str(img), conf=args.conf, imgsz=1280, device=0, verbose=False)[0]
        cv2.imwrite(str(out / img.name), r.plot())  # r.plot()=画好 OBB 的 BGR 图
        n = len(r.obb.cls) if r.obb is not None else 0
        print(f"[{i}/{len(imgs)}] {img.name}: {n} 框")
    print(f"\n完成，标注图已存：{out}")


if __name__ == "__main__":
    sys.exit(main())
