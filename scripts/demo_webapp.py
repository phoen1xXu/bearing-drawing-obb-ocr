"""可视化演示页面——参考厚江 Realmind 布局：左边原图叠检测框，右边摆正切片列表。

用法（.envs/det 环境）：
  .envs\\det\\python.exe scripts\\demo_webapp.py                # 默认 v2 best.pt，端口 8765，自动开浏览器
  ... scripts\\demo_webapp.py --weights "训练输出\\v3_s_1280\\weights\\best.pt" --port 8766
  冒烟/CI 环境不弹浏览器：加 --no-browser

功能：
- 页面清单取自 数据集/标注原始图/（png/jpg）；也可在页面上传新图（存进同目录）
- 点「开始识别」：整页按 1280/20% 重叠切片（与训练/step2 同参数）→ OBB 推理 →
  跨片合并（probiou NMS）→ 左图 SVG 叠框（按类着色、带序号）→ 右侧摆正切片卡片
- 切片 = 按长边摆正的透视矫正图（全分辨率）；「下载切片」打包 png + 清单 csv
- 纯标准库实现（http.server），不往锁定环境里装任何新依赖

约定：
- 几何口径与数据集一致：w>=h（w 为长边）、角度=长边与 x 轴夹角 [0,180)、y 向下顺时针为正
- 类别色序沿用 step2 调色板：框格=红、框格1=绿、框格2=蓝、框格3=黄、框格4=紫、框格5=青、其余=灰
"""
import argparse
import io
import json
import threading
import time
import webbrowser
import zipfile
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = ROOT / "数据集" / "标注原始图"
CACHE_DIR = ROOT / "训练输出" / "可视化缓存"

TILE = 1280
STRIDE = 1024          # 20% 重叠，与 step2/推理切片同参数
BATCH = 8              # 切片推理批大小
NMS_IOU = 0.55         # 跨片合并阈值（probiou）
VIEW_WIDTH = 1800      # 左侧预览图最大宽
CROP_VIEW_MAX = 320    # 卡片缩略图最长边（全分辨率原图另存）

PALETTE = ["#e5484d", "#30a46c", "#0091ff", "#ffb224", "#8e4ec6", "#00a2c7", "#8d8d8d"]


def imread_unicode(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def regularize(points):
    """四角点 -> 规整矩形，与 step1 同口径：返回 (cx,cy,w,h,angle_deg,corners)，w>=h。"""
    pts = np.asarray(points, dtype=np.float32)
    (cx, cy), (w, h), a = cv2.minAreaRect(pts)
    if w < h:
        w, h = h, w
        a += 90.0
    a %= 180.0
    return float(cx), float(cy), float(w), float(h), float(a), cv2.boxPoints(((cx, cy), (w, h), a))


def deskew(img, cx, cy, w, h, angle_deg):
    """按长边摆正的仿射旋转切片。旋转不改变手性，杜绝透视排序带来的镜像。

    180° 二义性（文字朝上还是朝下）OBB 几何本身无法判定，这里取旋转量最小的
    摆正（a<=90 转 a，否则转 a-180）；文字正反交由后续 OCR 阶段处理。
    """
    beta = angle_deg if angle_deg <= 90 else angle_deg - 180.0
    M = cv2.getRotationMatrix2D((cx, cy), beta, 1.0)
    M[0, 2] += w / 2.0 - cx
    M[1, 2] += h / 2.0 - cy
    return cv2.warpAffine(img, M, (int(round(w)), int(round(h))))


class App:
    def __init__(self, weights: Path, pages_dir: Path):
        import torch
        from ultralytics import YOLO
        assert torch.cuda.is_available(), "CUDA 不可用，拒绝启动（检查显卡驱动 / torch 版本）"
        self.lock = threading.Lock()
        self.model = YOLO(str(weights))
        self.model_names = {int(k): v for k, v in self.model.names.items()}
        self.weights = weights
        self.pages_dir = pages_dir
        self.cache = {}  # (page, conf) -> dets
        print(f"[模型] {weights}")
        print(f"[类别] {self.model_names}")

    def pages(self):
        names = []
        for pat in ("*.png", "*.jpg", "*.jpeg"):
            names += [p.name for p in self.pages_dir.glob(pat)]
        return sorted(set(names))

    def slice_predict(self, img, conf):
        """整页切片推理 + 跨片 NMS 合并，返回页坐标检测列表。"""
        import torch
        from ultralytics.utils.metrics import probiou
        H, W = img.shape[:2]
        xs = sorted(set(list(range(0, max(W - TILE, 0) + 1, STRIDE)) + ([W - TILE] if W > TILE else [])))
        ys = sorted(set(list(range(0, max(H - TILE, 0) + 1, STRIDE)) + ([H - TILE] if H > TILE else [])))
        tiles, origins = [], []
        for y0 in ys:
            for x0 in xs:
                tiles.append(np.ascontiguousarray(img[y0:y0 + TILE, x0:x0 + TILE]))
                origins.append((x0, y0))
        raw = []
        t0 = time.time()
        with self.lock:
            for i in range(0, len(tiles), BATCH):
                results = self.model.predict(tiles[i:i + BATCH], conf=conf, imgsz=TILE,
                                             device=0, verbose=False)
                for (x0, y0), r in zip(origins[i:i + BATCH], results):
                    if r.obb is None or len(r.obb.cls) == 0:
                        continue
                    xywhr = r.obb.xywhr.cpu().numpy()
                    for j in range(len(xywhr)):
                        cx, cy, w, h, ang = [float(v) for v in xywhr[j]]
                        corners = cv2.boxPoints(((cx + x0, cy + y0), (w, h), np.degrees(ang)))
                        raw.append((int(r.obb.cls[j]), float(r.obb.conf[j]), corners))
        dt = time.time() - t0
        # 跨片合并：按置信度贪心 NMS
        raw.sort(key=lambda d: -d[1])
        kept = []
        kept_t = torch.zeros(0, 5)
        for cls, cf, corners in raw:
            reg = regularize(corners)
            whr = torch.tensor([[reg[0], reg[1], reg[2], reg[3], np.radians(reg[4])]], dtype=torch.float32)
            if len(kept):
                from ultralytics.utils.metrics import probiou as _p
                iou = float(_p(whr, kept_t).max())
                if iou > NMS_IOU:
                    continue
            kept.append((cls, cf, reg))
            kept_t = torch.cat([kept_t, whr])
        print(f"[识别] 切片 {len(tiles)} 个，耗时 {dt:.1f}s，合并后 {len(kept)} 框")
        return kept

    def process(self, page: str, conf: float):
        key = (page, round(conf, 3))
        if key in self.cache:
            return self.cache[key]
        img = imread_unicode(self.pages_dir / page)
        assert img is not None, f"读不到页面 {page}"
        H, W = img.shape[:2]
        kept = self.slice_predict(img, conf)
        out_dir = CACHE_DIR / f"{Path(page).stem}_{int(conf * 100):02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        dets = []
        for i, (cls, cf, (cx, cy, w, h, ang, corners)) in enumerate(kept):
            crop = deskew(img, cx, cy, w, h, ang)
            crop_path = out_dir / f"crop_{i:03d}.png"
            imwrite_unicode(crop_path, crop)
            dets.append({
                "i": i, "cls": cls, "cls_name": self.model_names.get(cls, str(cls)),
                "conf": round(cf, 4), "w": round(w, 1), "h": round(h, 1),
                "angle": round(ang, 2),
                "poly": [round(float(v), 2) for v in corners.reshape(-1)],
                "crop_file": crop_path.name,
            })
        dets_meta = {"page": page, "conf": conf, "width": W, "height": H, "dets": dets}
        self.cache[key] = dets_meta
        return dets_meta


class Handler(BaseHTTPRequestHandler):
    app: App = None
    view_cache = {}

    def log_message(self, fmt, *args):  # 静默默认访问日志，保留自打印
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _query(self):
        return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}

    def do_GET(self):
        u = urlparse(self.path)
        q = self._query()
        try:
            if u.path == "/":
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/api/pages":
                self._json({"pages": self.app.pages(), "names": self.app.model_names,
                            "weights": str(self.app.weights), "palette": PALETTE})
            elif u.path == "/api/page_image":
                img = self.app.view_image(q["name"], int(q.get("w", VIEW_WIDTH)))
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                self._send(200, buf.tobytes(), "image/jpeg")
            elif u.path == "/api/crop":
                d = self.app.cache[(q["name"], float(q["conf"]))]
                det = d["dets"][int(q["i"])]
                p = CACHE_DIR / f"{Path(q['name']).stem}_{int(float(q['conf']) * 100):02d}" / det["crop_file"]
                self._send(200, np.fromfile(str(p), dtype=np.uint8).tobytes(), "image/png")
            elif u.path == "/api/crops_zip":
                name, conf = q["name"], float(q["conf"])
                d = self.app.cache[(name, conf)]
                stem = Path(name).stem
                buf = io.BytesIO()
                sub = f"{stem}_{int(conf * 100):02d}"
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    rows = ["序号,类别,置信度,长边px,短边px,角度deg"]
                    for det in d["dets"]:
                        p = CACHE_DIR / sub / det["crop_file"]
                        z.writestr(f"{sub}/{det['i']:03d}_{det['cls_name']}_{det['conf']:.2f}.png",
                                   np.fromfile(str(p), dtype=np.uint8).tobytes())
                        rows.append(f"{det['i']},{det['cls_name']},{det['conf']},{det['w']},{det['h']},{det['angle']}")
                    z.writestr(f"{sub}/识别清单.csv", "\ufeff" + "\n".join(rows))
                self._send(200, buf.getvalue(), "application/zip")
            else:
                self._json({"error": f"未知路径 {u.path}"}, 404)
        except Exception as e:
            self._json({"error": f"{e.__class__.__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        q = self._query()
        try:
            if u.path == "/api/process":
                t0 = time.time()
                d = self.app.process(q["name"], float(q.get("conf", 0.25)))
                self._json({**d, "seconds": round(time.time() - t0, 1)})
            else:
                self._json({"error": f"未知路径 {u.path}"}, 404)
        except Exception as e:
            self._json({"error": f"{e.__class__.__name__}: {e}"}, 500)

    def do_PUT(self):
        u = urlparse(self.path)
        q = self._query()
        try:
            if u.path != "/api/upload":
                self._json({"error": f"未知路径 {u.path}"}, 404)
                return
            name = Path(unquote(q.get("name", "upload.png"))).name  # 只留文件名防路径穿越
            if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                self._json({"error": "仅支持 png/jpg"}, 400)
                return
            length = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(length)
            im = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert im is not None, "不是有效图片"
            (self.app.pages_dir / name).write_bytes(data)
            self._json({"ok": True, "name": name})
        except Exception as e:
            self._json({"error": f"{e.__class__.__name__}: {e}"}, 500)


def App_view_image(self, name: str, width: int):
    key = (name, width)
    if key not in Handler.view_cache:
        img = imread_unicode(self.pages_dir / name)
        assert img is not None, f"读不到页面 {name}"
        h, w = img.shape[:2]
        if w > width:
            img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        Handler.view_cache[key] = img
    return Handler.view_cache[key]


App.view_image = App_view_image

HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>框格识别演示 — YOLO-OBB</title>
<style>
  :root { --bd:#e0e0e6; --fg:#1c1c1f; --mut:#77777f; --acc:#1a73e8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Microsoft YaHei",system-ui,sans-serif; color:var(--fg); background:#fafafa;
         display:flex; flex-direction:column; height:100vh; }
  header { display:flex; align-items:center; gap:10px; padding:8px 14px; background:#fff;
           border-bottom:1px solid var(--bd); flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0 10px 0 0; }
  header .badge { font-size:12px; color:var(--mut); background:#f1f3f4; border-radius:4px; padding:3px 8px; }
  select, input[type=number] { padding:5px 8px; border:1px solid var(--bd); border-radius:6px; font-size:13px; }
  input[type=number] { width:72px; }
  button { padding:6px 16px; border:none; border-radius:6px; font-size:13px; cursor:pointer; }
  button.primary { background:var(--acc); color:#fff; }
  button.primary:disabled { background:#9dc3f0; cursor:wait; }
  button.ghost { background:#eef1f5; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  main { flex:1; display:flex; min-height:0; }
  #left { flex:1; overflow:auto; padding:12px; }
  #stage { position:relative; width:max-content; margin:0 auto; box-shadow:0 1px 6px rgba(0,0,0,.15); background:#fff; }
  #stage img { display:block; }
  #stage svg { position:absolute; inset:0; width:100%; height:100%; }
  #stage svg polygon { fill:transparent; stroke-width:2; vector-effect:non-scaling-stroke; cursor:pointer; }
  #stage svg polygon.hl { stroke-width:4; filter:drop-shadow(0 0 3px currentColor); }
  #stage svg polygon.dim { opacity:.15; }
  #stage svg text { font-size:26px; paint-order:stroke; stroke:#fff; stroke-width:5px; pointer-events:none; }
  #right { width:440px; border-left:1px solid var(--bd); background:#fff; display:flex; flex-direction:column; }
  #right .hd { display:flex; align-items:center; justify-content:space-between; padding:10px 14px;
               border-bottom:1px solid var(--bd); }
  #right .hd b { font-size:14px; }
  #cards { flex:1; overflow-y:auto; padding:10px; display:flex; flex-direction:column; gap:8px; }
  .card { display:flex; gap:10px; border:1px solid var(--bd); border-radius:8px; padding:8px; cursor:pointer; }
  .card:hover { border-color:var(--acc); }
  .card.hl { border-color:var(--acc); background:#f0f6ff; }
  .card img { width:86px; height:64px; object-fit:contain; border:1px solid #eee; background:#fff; }
  .card .idx { width:22px; height:22px; border-radius:50%; color:#fff; font-size:12px; display:flex;
               align-items:center; justify-content:center; flex:none; }
  .card .meta { font-size:12px; line-height:1.7; }
  .card .meta b { font-size:13px; }
  .card .ocr { color:var(--mut); }
  #empty { color:var(--mut); text-align:center; margin-top:60px; font-size:13px; line-height:2; }
  #status { font-size:12px; color:var(--mut); }
</style>
</head>
<body>
<header>
  <h1>框格识别演示</h1>
  <span class="badge" id="model">模型加载中…</span>
  <select id="page"></select>
  <label style="font-size:13px">置信度 <input id="conf" type="number" min="0.05" max="0.95" step="0.05" value="0.25"></label>
  <button class="primary" id="run" onclick="process()">开始识别</button>
  <button class="ghost" onclick="file.click()">上传图片</button>
  <button class="ghost" id="dl" onclick="downloadZip()" disabled>下载切片</button>
  <span id="status"></span>
  <input type="file" id="file" accept=".png,.jpg,.jpeg" style="display:none" onchange="upload(this)">
</header>
<main>
  <div id="left"><div id="stage">
    <img id="img" alt="">
    <svg id="ov" xmlns="http://www.w3.org/2000/svg"></svg>
  </div></div>
  <div id="right">
    <div class="hd"><b>识别结果</b><span id="count" style="font-size:12px;color:#77777f"></span></div>
    <div id="cards"><div id="empty">选择页面后点「开始识别」<br>识别框会叠在左侧原图上，切片按长边摆正展示</div></div>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
let DETS = [], META = null, NAMES = {}, PALETTE = [];
const color = c => PALETTE[c % PALETTE.length];

async function init() {
  const r = await (await fetch('/api/pages')).json();
  NAMES = r.names; PALETTE = r.palette;
  $('model').textContent = '模型: ' + r.weights.split(/[\\/]/).slice(-3).join('/');
  $('page').innerHTML = r.pages.map(p => `<option>${p}</option>`).join('');
}
$('page').onchange = () => showPage($('page').value);

async function showPage(name) {
  $('ov').innerHTML = ''; DETS = []; renderCards();
  $('img').src = '/api/page_image?w=1800&name=' + encodeURIComponent(name);
  $('dl').disabled = true;
}

async function process() {
  const name = $('page').value, conf = parseFloat($('conf').value);
  $('run').disabled = true; $('run').textContent = '识别中…';
  $('status').textContent = '整页切片推理，约几秒到十几秒…';
  try {
    const r = await fetch(`/api/process?name=${encodeURIComponent(name)}&conf=${conf}`, {method:'POST'});
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    DETS = j.dets; META = j;
    drawOverlay();
    renderCards();
    $('status').textContent = `完成：${j.dets.length} 框 / ${j.seconds}s（${j.width}×${j.height}px）`;
    $('dl').disabled = false;
  } catch (e) { $('status').textContent = '失败：' + e.message; }
  $('run').disabled = false; $('run').textContent = '开始识别';
}

function drawOverlay() {
  const W = META.width, H = META.height;
  const svg = $('ov');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = DETS.map(d => {
    const p = d.poly, pts = [];
    for (let k = 0; k < 8; k += 2) pts.push(`${p[k]},${p[k+1]}`);
    const cx = (p[0]+p[2]+p[4]+p[6])/4, cy = (p[1]+p[3]+p[5]+p[7])/4;
    return `<polygon id="p${d.i}" points="${pts.join(' ')}" stroke="${color(d.cls)}" fill="${color(d.cls)}11"
      onclick="hl(${d.i})"><title>${d.i} ${d.cls_name} ${d.conf}</title></polygon>
      <text x="${cx}" y="${cy-8}" fill="${color(d.cls)}" text-anchor="middle" font-size="${W/55}">${d.i}</text>`;
  }).join('');
}

function renderCards() {
  if (!DETS.length) { $('cards').innerHTML = '<div id="empty">暂无结果</div>'; $('count').textContent=''; return; }
  $('count').textContent = `共 ${DETS.length} 个`;
  $('cards').innerHTML = DETS.map(d => `
    <div class="card" id="c${d.i}" onmouseenter="hl(${d.i})" onclick="hl(${d.i})">
      <span class="idx" style="background:${color(d.cls)}">${d.i}</span>
      <img src="/api/crop?conf=${META.conf}&name=${encodeURIComponent(META.page)}&i=${d.i}">
      <div class="meta">
        <b style="color:${color(d.cls)}">${d.cls_name}</b> ｜ 置信度 ${(d.conf*100).toFixed(1)}%<br>
        长边 ${d.w} × 短边 ${d.h} px ｜ 角度 ${d.angle}°<br>
        <span class="ocr">OCR / 语义解析：待接入</span>
      </div>
    </div>`).join('');
}

function hl(i) {
  document.querySelectorAll('#ov polygon').forEach(p => p.classList.remove('hl'));
  document.querySelectorAll('.card').forEach(c => c.classList.remove('hl'));
  const p = $('p'+i), c = $('c'+i);
  if (p) p.classList.add('hl');
  if (c) { c.classList.add('hl'); c.scrollIntoView({block:'nearest'}); }
}

async function upload(input) {
  const f = input.files[0]; if (!f) return;
  const r = await fetch('/api/upload?name=' + encodeURIComponent(f.name), {method:'PUT', body:f});
  const j = await r.json();
  if (j.error) { $('status').textContent = '上传失败：' + j.error; return; }
  const sel = $('page');
  if (![...sel.options].some(o => o.value === j.name || o.text === j.name)) {
    sel.add(new Option(j.name, j.name), [...sel.options].findIndex(o => o.text > j.name) === -1 ? null : [...sel.options].findIndex(o => o.text > j.name));
    sel.value = j.name;
  }
  sel.value = j.name; sel.onchange(); input.value = '';
  $('status').textContent = '已上传 ' + j.name;
}

async function downloadZip() {
  const name = $('page').value, conf = parseFloat($('conf').value);
  window.open(`/api/crops_zip?name=${encodeURIComponent(name)}&conf=${conf}`);
}
init();
</script>
</body>
</html>
"""


def parse_args():
    p = argparse.ArgumentParser(description="框格识别可视化演示页（参考厚江 Realmind 布局）")
    p.add_argument("--weights", default=str(ROOT / "训练输出" / "v2_s_1280" / "weights" / "best.pt"),
                   help="默认 v2 best.pt；v3 训完后传 v3 的路径即可")
    p.add_argument("--pages-dir", default=str(PAGES_DIR), help="待处理图片目录")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="不自动打开浏览器（脚本验证用）")
    return p.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    assert weights.exists(), f"找不到权重 {weights}"
    Handler.app = App(weights, Path(args.pages_dir))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"[服务] {url}  （Ctrl+C 退出）")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[退出]")


if __name__ == "__main__":
    main()
