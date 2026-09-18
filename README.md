# 轴承图纸框格检测与 OCR 识别（YOLO11s-OBB + Qwen3-VL）

对扫描/绘制的轴承图纸（PDF/TIF，~9350px 原生大图）做框格级信息提取的完整工程：
**整页渲染 → 1280 tile 切片 → YOLO11s-OBB 旋转框检测 → Qwen3-VL-2B / RapidOCR 读取 → 结构化结果**。
开发机（RTX 4060 8G）本地训练，部署机（T1000 4G）完全离线推理。

## 总体流程

```
PDF/TIF ──render_dataset──> 400DPI PNG（sheet 级）
        ──X-AnyLabeling 四点标注──> 标注原始图/
        ──step1 清洗──> 标注黄金层/（LabelMe JSON + golden_summary.csv）
        ──step2 构建──> 数据集/<name>/（tile 切片 + 尺度档 + 旋转派生 + YOLO-OBB 格式）
        ──step3 合成──> copy-paste 实例合成 + 光度退化（只进 train）
        ──train_obb──> 训练输出/<name>_s_1280/weights/best.pt
        ──eval_obb / eval_deploy_scale──> 指标评估 / 部署尺度验收
        ──demo_webapp──> 浏览器可视化演示（左原图叠框、右摆正切片）
```

v4 关键改进：部署时喂 1K 低分辨率全图会零检出（v2 权重 1K 召回 0%），v4 数据集加入
多尺度档（s50/s33/s25/full）扩充训练分布，`eval_deploy_scale.py` 为该场景的验收工具。

## 环境

两个独立 venv（路径式，Python 3.11 锁定，Windows 原生、禁用 WSL2）：

| 环境 | 路径 | 用途 | 依赖清单 |
|---|---|---|---|
| det | `.envs/det/` | 检测/预处理/训练/导出（torch 2.13.0+cu126、ultralytics） | `requirements-det.txt` |
| read | `.envs/read/` | OCR/多模态客户端（rapidocr、httpx） | `requirements-read.txt` |

```bash
# 重建环境后自检（对应 文档/环境配置文档.md 验收清单）
.envs/det/python.exe verify_env.py det
.envs/read/python.exe verify_env.py read

# 多模态推理走 llama.cpp 官方 llama-server（Qwen3-VL-2B GGUF + mmproj），
# 启动命令与环境细节见 文档/环境配置文档.md §2.4
```

## 常用命令

```bash
P=.envs/det/python.exe

$P scripts/render_dataset.py                        # PDF/TIF → 400DPI PNG
$P scripts/step1_clean_annotations.py               # 标注清洗 → 黄金层
$P scripts/step2_build_dataset.py --name v4 --scale-tiers s50,s33,s25,full
$P scripts/step3_synthesize.py --name v4            # 合成扩充（先 --smoke 验证）
$P scripts/train_obb.py --name v4                   # 热启动默认取上一版 best.pt
$P scripts/eval_obb.py --name v4                    # test 集指标评估；--viz 推理看图
$P scripts/eval_obb.py --name v4 --data 数据集/v4/data_scaleval.yaml --split val   # 尺度档评测
$P scripts/eval_deploy_scale.py --widths 1024,2048 --weights 训练输出/v4_s_1280/weights/best.pt
$P scripts/demo_webapp.py                           # 演示页，默认端口 8765
```

## 目录结构

```
scripts/        全流程脚本（数据管线 / 训练 / 评估 / 演示）
文档/           技术文档、环境配置、训练日志、教程、竞品分析
竞品文档/       竞品原始资料（PDF/截图，仅供内部参考）
数据集/         原始图/黄金层/训练集（1.8G，不入 git）
训练输出/ runs/ weights/   训练产物与权重（不入 git）
.envs/          det/read 两套 venv（8.7G，可由 requirements 重建）
verify_env.py   环境验收脚本
```

大数据文件（数据集、权重、训练输出、venv）均不进 git，换机器时按
`文档/环境配置文档.md` 的离线物料清单同步或重建。

## 文档索引

- [文档/环境配置文档.md](文档/环境配置文档.md) — 双机环境安装、排障记录、显存纪律（**换机器先读这个**）
- 文档/轴承图纸检测计划自动生成项目技术文档.md — 主技术文档
- 文档/训练日志.md — 各版本数据集与训练实验记录
- 文档/竞品infra-CONVERT综合分析.md、文档/竞品厚江Realmind气泡图技术路径反推.md — 竞品分析
