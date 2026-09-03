"""把 数据集/ 下所有 PDF/TIF 页面渲染为 400DPI 原生分辨率 PNG，供 sheet 级 OBB 标注用。

用法：E:\ClaudeFlies\yoloOBB_OCR_qwenvl\.envs\det\python.exe scripts\render_dataset.py
输出：数据集/标注原始图/<文件名>_p<NN>.png（一张 PNG = 一张图纸 sheet）
注意：与推理管线同为 400DPI（技术文档 §5.2），保证标注坐标与推理 tile 坐标同尺度。
"""
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent / "数据集"
OUT = ROOT / "标注原始图"
DPI = 400


def sanitize(name: str) -> str:
    return name.replace("#", "_").replace(" ", "_")


def render_pdfs() -> None:
    zoom = fitz.Matrix(DPI / 72, DPI / 72)
    for pdf in sorted(ROOT.glob("*.pdf")):
        stem = sanitize(pdf.stem)
        with fitz.open(pdf) as doc:
            for i, page in enumerate(doc, 1):
                pix = page.get_pixmap(matrix=zoom)
                dst = OUT / f"{stem}_p{i:02d}.png"
                pix.save(str(dst))
                print(f"{dst.name}  {pix.width}x{pix.height}  {dst.stat().st_size / 1e6:.1f}MB")


def render_tifs() -> None:
    # tifffile 解 CCITT G4 需缺省未装的 imagecodecs；cv2 在 Windows 上读不了中文路径；
    # PIL 内置 libtiff，G4 与中文路径都没问题
    import numpy as np
    from PIL import Image, ImageSequence

    for tif in sorted(ROOT.glob("*.tif")):
        stem = sanitize(tif.stem)
        with Image.open(tif) as im:
            for i, page in enumerate(ImageSequence.Iterator(im), 1):
                arr = np.asarray(page.convert("L"))
                dst = OUT / f"{stem}_p{i:02d}.png"
                Image.fromarray(arr).save(str(dst))
                h, w = arr.shape
                print(f"{dst.name}  {w}x{h}  {dst.stat().st_size / 1e6:.1f}MB")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    render_pdfs()
    render_tifs()
    pngs = list(OUT.glob("*.png"))
    total = sum(f.stat().st_size for f in pngs)
    print(f"\n合计 {len(pngs)} 张 PNG，{total / 1e9:.2f} GB → {OUT}")
