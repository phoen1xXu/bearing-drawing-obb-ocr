# -*- coding: utf-8 -*-
"""开发环境验收脚本 —— 对应《环境配置文档》第 6 章开发机验收清单。

用法（在对应环境中运行）：
    <env>\\python.exe verify_env.py det    # 检测链环境
    <env>\\python.exe verify_env.py read   # 读取链环境
"""
import sys
import tempfile
from pathlib import Path

RESULTS = []


def check(name, fn):
    try:
        detail = fn()
        RESULTS.append((True, name, detail or "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((False, name, f"{type(e).__name__}: {e}"))


def check_det():
    import torch

    def torch_cuda():
        assert torch.cuda.is_available(), "CUDA 不可用"
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        return f"{name}, sm_{cap[0]}{cap[1]}, torch {torch.__version__}"

    def yolo_import():
        import ultralytics

        return f"ultralytics {ultralytics.__version__}"

    def pdf_render():
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)  # A4 @72dpi
        pix = page.get_pixmap(dpi=400)
        assert pix.width > 3000, f"400DPI 渲染宽度异常: {pix.width}"
        return f"A4@400DPI = {pix.width}x{pix.height}px, PyMuPDF {pymupdf.__version__}"

    def tif_multipage():
        import cv2
        import numpy as np
        import tifffile

        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "multi.tif")
            pages = (np.zeros((100, 100), np.uint8), np.full((100, 100), 255, np.uint8))
            tifffile.imwrite(p, np.stack(pages))
            ok, imgs = cv2.imreadmulti(p, flags=cv2.IMREAD_GRAYSCALE)
            assert ok and len(imgs) == 2, f"imreadmulti 页数异常: {len(imgs)}"
        return "tifffile 写 + cv2.imreadmulti 读 2 页 OK"

    def obb_warp():
        import cv2
        import numpy as np

        src = np.float32([[0, 0], [100, 0], [100, 40], [0, 40]])
        dst = np.float32([[0, 0], [100, 0], [100, 40], [0, 40]])
        m = cv2.getPerspectiveTransform(src, dst)
        assert m.shape == (3, 3)
        return "getPerspectiveTransform OK（转平工序依赖）"

    check("torch CUDA", torch_cuda)
    check("ultralytics", yolo_import)
    check("PyMuPDF 400DPI 渲染", pdf_render)
    check("TIF 多页解析", tif_multipage)
    check("OpenCV 透视变换", obb_warp)


def check_read():
    def rapidocr():
        from rapidocr_onnxruntime import RapidOCR
        import numpy as np

        ocr = RapidOCR()
        img = np.full((64, 200, 3), 255, np.uint8)
        result, _ = ocr(img)
        return f"RapidOCR 初始化+推理 OK（空白图 {0 if result is None else len(result)} 条文本）"

    def llama_cpp():
        import llama_cpp

        v = getattr(llama_cpp, "__version__", "unknown")
        return f"llama-cpp-python {v} 可导入"

    def hf_hub():
        import huggingface_hub

        return f"huggingface_hub {huggingface_hub.__version__}"

    check("RapidOCR CPU 推理", rapidocr)
    check("llama_cpp 导入", llama_cpp)
    check("huggingface_hub", hf_hub)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "det"
    print(f"===== 环境验收：{mode} =====")
    if mode == "det":
        check_det()
    else:
        check_read()

    fails = 0
    for ok, name, detail in RESULTS:
        mark = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"[{mark}] {name}: {detail}")
    print(f"===== 结果：{len(RESULTS) - fails}/{len(RESULTS)} 通过 =====")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
