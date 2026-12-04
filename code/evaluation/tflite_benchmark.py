#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KIỂM THỬ & SO SÁNH NHIỀU MODEL YOLO (TFLite) TRÊN MÁY TÍNH – bản Python của màn hình
"Đánh giá & so sánh" trong app Android (Demo_xe).

Làm GIỐNG HỆT app:
  - Đọc danh sách model từ thư mục assets/models (models.json + mỗi thư mục con 1 file .tflite + labels.txt)
  - Tiền xử lý: letterbox giữ tỉ lệ, nền xám 114, RGB/255, tự nhận NCHW/NHWC, FLOAT32/INT8/UINT8
  - Giải mã đầu ra [1,4+nc,N] / [1,N,4+nc] / end2end [1,N,6]; NMS theo lớp (IoU 0.5), tối đa 300 hộp
  - P/R/F1 tại ngưỡng tin cậy chọn (mặc định 0.25), ghép cặp tham lam IoU 0.5 cùng lớp
  - AP từng lớp, mAP@0.5, mAP@0.5:0.95 (nội suy 101 điểm như Ultralytics), tính từ conf >= 0.01
  - Khoảng tin cậy 95% bằng bootstrap theo ảnh (ghép cặp giữa các model) + chênh lệch so với model gốc
  - Đo thời gian: warm-up 5 lần/model, thứ tự chạy xoay vòng, báo cả trung bình và trung vị

Cách chạy nhanh (VS Code: mở thư mục này, bấm F5 hoặc ▶) hoặc trong terminal:
  python kiem_thu_model.py                       -> hiện hộp thoại chọn thư mục ảnh
  python kiem_thu_model.py --models "path/to/models" --data "datasets/pests_in_cucumber_clean/test" --conf 0.25
Chạy xong sẽ mở cửa sổ xem kết quả: ảnh của các model đặt cạnh nhau, có vẽ bounding box
(← → để chuyển ảnh, kéo thanh để đổi ngưỡng tin cậy, Esc để đóng; --no-show để không mở).

Kết quả được lưu trong thư mục ket_qua_<ngày_giờ>/: bao_cao.txt, chi_so.csv, ap_theo_lop.csv,
du_doan_tung_anh.csv, bieu_do.png, anh/ (ảnh so sánh cạnh nhau).
"""
import argparse
import csv
import io
import json
import math
import os
import platform
import sys
import time
import zipfile
from datetime import datetime

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("Thiếu thư viện OpenCV. Chạy: pip install -r requirements.txt")
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Thiếu thư viện Pillow. Chạy: pip install -r requirements.txt")

# ------------------------------------------------------------------ thông số GIỐNG APP
DEFAULT_CONF = 0.25          # Detector.DEFAULT_CONF
EVAL_NMS_IOU = 0.5           # Evaluator.EVAL_NMS_IOU
MIN_CONF = 0.01              # Evaluator.MIN_CONF
MATCH_IOU = 0.5              # Evaluator.MATCH_IOU
BOOT_N = 1000                # Evaluator.BOOT_N
WARMUP = 5                   # CompareActivity.WARMUP
MAX_SIDE = 1280              # CompareActivity.MAX_SIDE
MAX_CANDIDATES = 1000        # YoloDecoder.maxCandidates
MAX_DETECTIONS = 300         # YoloDecoder.maxDetections
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

APP_MODELS = r"path/to/models"
APP_DATA = r"datasets/pests_in_cucumber_clean/test"


PALETTE = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 220, 220), (255, 0, 255),
           (0, 140, 255), (255, 255, 0), (128, 0, 255)]


# ================================================================== tiện ích file (hỗ trợ đường dẫn tiếng Việt)

def imread(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img, quality=88):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(path)


def load_interpreter(path, threads):
    """Ưu tiên LiteRT (ai-edge-litert), dự phòng tflite-runtime hoặc TensorFlow."""
    errs = []
    for mod in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
        try:
            if mod == "tensorflow.lite":
                import tensorflow as tf
                Interp = tf.lite.Interpreter
            else:
                Interp = __import__(mod, fromlist=["Interpreter"]).Interpreter
            it = Interp(model_path=path, num_threads=threads)
            it.allocate_tensors()
            return it
        except Exception as e:  # noqa: BLE001
            errs.append(f"{mod}: {e}")
    sys.exit("Không nạp được TFLite. Cài: pip install ai-edge-litert\n" + "\n".join(errs))


# ================================================================== danh sách model (giống ModelRegistry)

class ModelInfo:
    def __init__(self, mid, name, short, model_path, labels_path, desc=""):
        self.id, self.name, self.short = mid, name, short
        self.model_path, self.labels_path, self.desc = model_path, labels_path, desc


def find_models(models_dir):
    models, default_id = [], None
    root_parent = os.path.dirname(os.path.abspath(models_dir))   # "models/xxx" trong json tính từ assets/

    def resolve(p):
        p = p.replace("\\", "/")
        for base in (root_parent, models_dir):
            q = os.path.join(base, p)
            if os.path.exists(q):
                return q
        return os.path.join(root_parent, p)

    js = os.path.join(models_dir, "models.json")
    if os.path.exists(js):
        try:
            root = json.load(open(js, encoding="utf-8"))
            default_id = root.get("default")
            for o in root.get("models", []):
                mid = o["id"]
                d = o.get("dir", "models/" + mid)
                mp = resolve(o.get("model", d + "/model.tflite"))
                lp = resolve(o.get("labels", d + "/labels.txt"))
                if not os.path.exists(mp):
                    print(f"  (bỏ qua {mid}: không thấy {mp})")
                    continue
                models.append(ModelInfo(mid, o.get("name", mid), o.get("short", mid), mp, lp, o.get("description", "")))
        except Exception as e:  # noqa: BLE001
            print("Không đọc được models.json, chuyển sang tự quét:", e)
    for d in sorted(os.listdir(models_dir)):
        full = os.path.join(models_dir, d)
        if not os.path.isdir(full) or any(m.id == d for m in models):
            continue
        tfl = [f for f in sorted(os.listdir(full)) if f.endswith(".tflite")]
        if tfl:
            models.append(ModelInfo(d, d, d, os.path.join(full, tfl[0]), os.path.join(full, "labels.txt")))
    return models, default_id


# ================================================================== Detector + YoloDecoder (giống app)

class Letterbox:
    def __init__(self, pad_x, pad_y, draw_w, draw_h):
        self.pad_x, self.pad_y, self.draw_w, self.draw_h = pad_x, pad_y, draw_w, draw_h

    @staticmethod
    def fit(sw, sh, dw, dh):
        r = min(dw / sw, dh / sh)
        nw, nh = max(1, round(sw * r)), max(1, round(sh * r))
        return Letterbox((dw - nw) // 2, (dh - nh) // 2, nw, nh)


class Detector:
    def __init__(self, info, threads=4):
        self.info = info
        self.it = load_interpreter(info.model_path, threads)
        ind = self.it.get_input_details()[0]
        outd = self.it.get_output_details()[0]
        s = list(ind["shape"])
        if len(s) != 4:
            raise ValueError(f"Đầu vào phải 4 chiều, nhận {s}")
        if s[1] == 3 and s[3] != 3:
            self.nchw, self.in_h, self.in_w = True, s[2], s[3]
        else:
            self.nchw, self.in_h, self.in_w = False, s[1], s[2]
        self.in_idx, self.in_type = ind["index"], ind["dtype"]
        self.in_q = ind.get("quantization", (0.0, 0))
        self.out_idx, self.out_type = outd["index"], outd["dtype"]
        self.out_q = outd.get("quantization", (0.0, 0))
        self.out_shape = [int(v) for v in outd["shape"]]
        self.model_bytes = os.path.getsize(info.model_path)
        self.labels = self._labels()
        self._setup_decoder()
        self.pixel_coords = None

    # ---------------- nhãn: labels.txt, nếu thiếu thì đọc metadata.json nhúng trong .tflite
    def _labels(self):
        try:
            with open(self.info.labels_path, encoding="utf-8") as f:
                lab = [l.strip() for l in f if l.strip()]
            if lab:
                return lab
        except OSError:
            pass
        try:
            with zipfile.ZipFile(self.info.model_path) as z:
                meta = json.loads(z.read("metadata.json"))
            names = meta.get("names", {})
            return [names[k] for k in sorted(names, key=lambda x: int(x))]
        except Exception:  # noqa: BLE001
            return []

    def _setup_decoder(self):
        sh = self.out_shape
        if len(sh) == 3:
            a, b = sh[1], sh[2]
        elif len(sh) == 2:
            a, b = sh[0], sh[1]
        else:
            raise ValueError(f"Không hỗ trợ đầu ra {sh}")
        nc = len(self.labels)
        e2e = (b in (6, 7)) and a > b and (nc == 0 or nc + 4 != b)
        if e2e:
            self.layout, self.num_anchors, self.num_ch, self.nc = "END2END", a, b, max(nc, 1)
        elif nc > 0 and a == nc + 4:
            self.layout, self.num_ch, self.num_anchors, self.nc = "CHANNELS_FIRST", a, b, nc
        elif nc > 0 and b == nc + 4:
            self.layout, self.num_ch, self.num_anchors, self.nc = "CHANNELS_LAST", b, a, nc
        elif a < b:
            self.layout, self.num_ch, self.num_anchors, self.nc = "CHANNELS_FIRST", a, b, a - 4
        else:
            self.layout, self.num_ch, self.num_anchors, self.nc = "CHANNELS_LAST", b, a, b - 4

    def input_desc(self):
        t = np.dtype(self.in_type).name.upper()
        return (f"[1,3,{self.in_h},{self.in_w}] NCHW " if self.nchw else f"[1,{self.in_h},{self.in_w},3] NHWC ") + t

    def output_desc(self):
        return f"{self.out_shape} {self.layout}"

    def label(self, c):
        return self.labels[c] if 0 <= c < len(self.labels) else f"class_{c}"

    # ---------------- 1 lần nhận dạng: trả về (hộp, pre_ms, infer_ms, post_ms)
    def detect(self, img_bgr, conf, iou):
        t0 = time.perf_counter()
        h, w = img_bgr.shape[:2]
        lb = Letterbox.fit(w, h, self.in_w, self.in_h)
        canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        canvas[lb.pad_y:lb.pad_y + lb.draw_h, lb.pad_x:lb.pad_x + lb.draw_w] = \
            cv2.resize(rgb, (lb.draw_w, lb.draw_h), interpolation=cv2.INTER_LINEAR)
        x = canvas.astype(np.float32) / 255.0
        if np.dtype(self.in_type) != np.float32:
            scale, zero = self.in_q if self.in_q[0] else (1 / 255.0, 0)
            info = np.iinfo(self.in_type)
            x = np.clip(np.round(x / scale) + zero, info.min, info.max).astype(self.in_type)
        x = x.transpose(2, 0, 1)[None] if self.nchw else x[None]
        x = np.ascontiguousarray(x)
        t1 = time.perf_counter()
        self.it.set_tensor(self.in_idx, x)
        self.it.invoke()
        out = self.it.get_tensor(self.out_idx)
        t2 = time.perf_counter()
        o = out.reshape(-1).astype(np.float32)
        if np.dtype(self.out_type) != np.float32:
            o = (o - self.out_q[1]) * self.out_q[0]
        boxes = self._decode(o, lb, conf, iou)
        t3 = time.perf_counter()
        return boxes, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3

    def _decode(self, o, lb, conf, iou_thr):
        N, C = self.num_anchors, self.num_ch
        m = o.reshape(C, N) if self.layout == "CHANNELS_FIRST" else o.reshape(N, C).T   # [C, N]
        if self.pixel_coords is None:                       # quyết định 1 lần như app
            self.pixel_coords = float(np.abs(m[:4, :min(N, 4000)]).max()) > 2.5
        sx = 1.0 if self.pixel_coords else float(self.in_w)
        sy = 1.0 if self.pixel_coords else float(self.in_h)
        if self.layout == "END2END":
            score, cls = m[4], m[5].astype(int)
            x1, y1, x2, y2 = m[0] * sx, m[1] * sy, m[2] * sx, m[3] * sy
        else:
            sc = m[4:4 + self.nc]
            cls = sc.argmax(0)
            score = sc[cls, np.arange(N)]
            cx, cy, bw, bh = m[0] * sx, m[1] * sy, m[2] * sx, m[3] * sy
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        keep = np.where(score >= conf)[0][:20000]
        x1 = np.clip((x1[keep] - lb.pad_x) / lb.draw_w, 0, 1)
        x2 = np.clip((x2[keep] - lb.pad_x) / lb.draw_w, 0, 1)
        y1 = np.clip((y1[keep] - lb.pad_y) / lb.draw_h, 0, 1)
        y2 = np.clip((y2[keep] - lb.pad_y) / lb.draw_h, 0, 1)
        s, c = score[keep], cls[keep]
        ok = ((x2 - x1) > 1e-4) & ((y2 - y1) > 1e-4)
        b = np.stack([x1, y1, x2, y2], 1)[ok]
        s, c = s[ok], c[ok]
        if len(s) == 0:
            return []
        order = np.argsort(-s, kind="stable")[:MAX_CANDIDATES]
        b, s, c = b[order], s[order], c[order]
        out = []
        removed = np.zeros(len(s), bool)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        for a in range(len(s)):
            if removed[a]:
                continue
            out.append((float(b[a, 0]), float(b[a, 1]), float(b[a, 2]), float(b[a, 3]), float(s[a]), int(c[a])))
            if len(out) >= MAX_DETECTIONS:
                break
            if self.layout == "END2END":
                continue
            rest = np.arange(a + 1, len(s))
            rest = rest[~removed[rest] & (c[rest] == c[a])]
            if len(rest) == 0:
                continue
            iw = np.minimum(b[a, 2], b[rest, 2]) - np.maximum(b[a, 0], b[rest, 0])
            ih = np.minimum(b[a, 3], b[rest, 3]) - np.maximum(b[a, 1], b[rest, 1])
            inter = np.where((iw > 0) & (ih > 0), iw * ih, 0)
            io = inter / (area[a] + area[rest] - inter)
            removed[rest[io > iou_thr]] = True
        return out


# ================================================================== Evaluator (giống app)

def iou_one(d, g):
    iw = min(d[2], g[2]) - max(d[0], g[0])
    ih = min(d[3], g[3]) - max(d[1], g[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    u = (d[2] - d[0]) * (d[3] - d[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
    return 0.0 if u <= 0 else inter / u


def parse_yolo_labels(text):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        t = line.replace(",", " ").split()
        if len(t) < 5:
            continue
        try:
            c = int(float(t[0]))
            v = [float(x) for x in t[1:]]
        except ValueError:
            continue
        if len(t) in (5, 6):
            cx, cy, w, h = v[:4]
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:
            xs, ys = v[0::2], v[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        x1, y1, x2, y2 = [min(1.0, max(0.0, z)) for z in (x1, y1, x2, y2)]
        if x2 <= x1 or y2 <= y1:
            continue
        out.append((x1, y1, x2, y2, 1.0, c))
    return out


def filt(dets, conf):
    return [d for d in dets if d[4] >= conf]


def sorted_desc(dets):
    return sorted(dets, key=lambda d: -d[4])


def greedy_match(dets_sorted, gt, thr):
    tp = [False] * len(dets_sorted)
    used = [False] * len(gt)
    for i, d in enumerate(dets_sorted):
        best, best_iou = -1, thr
        for j, g in enumerate(gt):
            if used[j] or g[5] != d[5]:
                continue
            v = iou_one(d, g)
            if v >= best_iou:
                best_iou, best = v, j
        if best >= 0:
            used[best] = True
            tp[i] = True
    return tp


def prf(samples, m, conf, thr):
    tp = fp = fn = 0
    for s in samples:
        if s["gt"] is None:
            continue
        d = sorted_desc(filt(s["dets"][m], conf))
        t = sum(greedy_match(d, s["gt"], thr))
        tp, fp, fn = tp + t, fp + len(d) - t, fn + len(s["gt"]) - t
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, P=p, R=r, F1=f1)


def compute_ap(rec, pre):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], pre, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def gt_per_class(samples, nc):
    n = np.zeros(nc, int)
    for s in samples:
        if s["gt"] is not None:
            for g in s["gt"]:
                if 0 <= g[5] < nc:
                    n[g[5]] += 1
    return n


THRS = [float(np.float32(0.5) + np.float32(0.05) * np.float32(k)) for k in range(10)]


def ap_per_class(samples, m, nc, thr):
    n_gt = gt_per_class(samples, nc)
    recs = []
    for s in samples:
        if s["gt"] is None:
            continue
        d = sorted_desc(filt(s["dets"][m], MIN_CONF))
        tp = greedy_match(d, s["gt"], thr)
        recs += [(d[i][4], tp[i], d[i][5]) for i in range(len(d))]
    recs.sort(key=lambda r: -r[0])
    ap = np.full(nc, np.nan)
    for c in range(nc):
        if n_gt[c] == 0:
            continue
        flags = np.array([r[1] for r in recs if r[2] == c], bool)
        ctp = np.cumsum(flags)
        cfp = np.cumsum(~flags)
        rec = ctp / n_gt[c] if len(flags) else np.array([])
        pre = ctp / np.maximum(ctp + cfp, 1) if len(flags) else np.array([])
        ap[c] = compute_ap(rec, pre)
    return ap


def nanmean(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.any(~np.isnan(a)) else float("nan")


def map5095(samples, m, nc):
    v = [nanmean(ap_per_class(samples, m, nc, t)) for t in THRS]
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def agreement(samples, a, b, conf):
    matched = na = nb = 0
    for s in samples:
        da = sorted_desc(filt(s["dets"][a], conf))
        db = filt(s["dets"][b], conf)
        matched += sum(greedy_match(da, db, MATCH_IOU))
        na += len(da)
        nb += len(db)
    return 1.0 if na + nb == 0 else 2.0 * matched / (na + nb)


# ---------------- bootstrap (giống Evaluator.prepare / weightedMap / bootstrap)

def bootstrap(samples, M, nc, base, B, seed=12345):
    lab = [s for s in samples if s["gt"] is not None]
    S = len(lab)
    gt_img = np.zeros((S, nc))
    for i, s in enumerate(lab):
        for g in s["gt"]:
            if 0 <= g[5] < nc:
                gt_img[i, g[5]] += 1
    prep = {}   # (m, t, c) -> (img_idx array, tp array)
    for m in range(M):
        sd = [sorted_desc(filt(s["dets"][m], MIN_CONF)) for s in lab]
        for t, thr in enumerate(THRS):
            recs = []
            for i in range(S):
                tp = greedy_match(sd[i], lab[i]["gt"], thr)
                recs += [(sd[i][k][4], tp[k], sd[i][k][5], i) for k in range(len(sd[i]))]
            recs.sort(key=lambda r: -r[0])
            for c in range(nc):
                rr = [r for r in recs if r[2] == c]
                prep[(m, t, c)] = (np.array([r[3] for r in rr], int), np.array([r[1] for r in rr], bool))

    def wmap(m, w, allthr):
        n_gt = w @ gt_img
        vals = []
        for t in range(10 if allthr else 1):
            aps = []
            for c in range(nc):
                if n_gt[c] <= 0:
                    continue
                im, tp = prep[(m, t, c)]
                ww = w[im]
                keep = ww > 0
                ww, tpk = ww[keep], tp[keep]
                ctp = np.cumsum(ww * tpk)
                cfp = np.cumsum(ww * ~tpk)
                rec = ctp / n_gt[c]
                pre = ctp / np.maximum(ctp + cfp, 1e-12)
                aps.append(compute_ap(rec, pre))
            if aps:
                vals.append(np.mean(aps))
        return float(np.mean(vals)) if vals else float("nan")

    rng = np.random.default_rng(seed)
    v50 = np.zeros((M, B))
    v95 = np.zeros((M, B))
    for b in range(B):
        w = np.bincount(rng.integers(0, S, S), minlength=S).astype(float)
        for m in range(M):
            v50[m, b] = wmap(m, w, False)
            v95[m, b] = wmap(m, w, True)
        if (b + 1) % 100 == 0:
            print(f"\r  bootstrap {b + 1}/{B}", end="", flush=True)
    print()
    ones = np.ones(S)
    e50 = np.array([wmap(m, ones, False) for m in range(M)])
    e95 = np.array([wmap(m, ones, True) for m in range(M)])

    def basic(est, arr):
        return [2 * est - np.nanpercentile(arr, 97.5), 2 * est - np.nanpercentile(arr, 2.5)]

    def pcent(est, arr):
        arr = arr[~np.isnan(arr)]
        return float(np.mean(np.abs(arr - est) >= abs(est))) if len(arr) else float("nan")

    r = dict(B=B, ci50=[], ci95=[], d50=[], d95=[], p50=[], p95=[])
    for m in range(M):
        r["ci50"].append(basic(e50[m], v50[m]))
        r["ci95"].append(basic(e95[m], v95[m]))
        a, c = v50[m] - v50[base], v95[m] - v95[base]
        da, dc = e50[m] - e50[base], e95[m] - e95[base]
        r["d50"].append([da] + basic(da, a))
        r["d95"].append([dc] + basic(dc, c))
        r["p50"].append(1.0 if m == base else pcent(da, a))
        r["p95"].append(1.0 if m == base else pcent(dc, c))
    return r


# ================================================================== bảng & báo cáo

class Report:
    def __init__(self):
        self.lines = []

    def add(self, s=""):
        self.lines.append(s)
        print(s)

    def table(self, title, header, rows):
        """rows: (nhãn, [ô chữ], [giá trị số hoặc None], rule) – rule 1: cao tốt, -1: thấp tốt, 0: không so."""
        self.add("")
        self.add(f"== {title} ==")
        self.add("Chỉ số | " + " | ".join(header))
        for label, cells, vals, rule in rows:
            best = -1
            if rule and vals is not None and len(vals) > 1:
                vv = [v for v in vals if v is not None and not np.isnan(v)]
                if vv and not all(v == vv[0] for v in vv):
                    best = int(np.nanargmax(vals) if rule > 0 else np.nanargmin(vals))
            self.add(label + " | " + " | ".join(c + (" ✓" if i == best else "") for i, c in enumerate(cells)))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


def pct(v):
    return "–" if v is None or np.isnan(v) else f"{v * 100:.1f}%"


def ms(v):
    return f"{v:.1f} ms"


def speed_rows(t, M):
    rows = []

    def srow(label, vals, rule, fps=False):
        mn, mx = min(vals), max(vals)
        tie = mx <= 0 or (mx - mn) / mx < 0.03
        cells = [f"{v:.1f}" if fps else ms(v) for v in vals]
        return (label, cells, None if tie else vals, 0 if tie else rule)

    rows.append(srow("Tiền xử lý", [x["pre"] for x in t], -1))
    rows.append(srow("Suy luận", [x["inf"] for x in t], -1))
    rows.append(srow("Hậu xử lý (NMS)", [x["post"] for x in t], -1))
    rows.append(srow("Tổng (trung bình)", [x["tot"] for x in t], -1))
    rows.append(srow("Suy luận (trung vị)", [x["inf_med"] for x in t], -1))
    rows.append(srow("Tổng (trung vị)", [x["tot_med"] for x in t], -1))
    rows.append(srow("FPS ước tính", [1000.0 / max(1e-3, x["tot_med"]) for x in t], 1, fps=True))
    rows.append(("Suy luận min–max", [f"{x['inf_min']:.0f}–{x['inf_max']:.0f} ms" for x in t], None, 0))
    return rows


def run_order(i, k, M):
    rev = (i // M) % 2 == 1
    pos = M - 1 - k if rev else k
    return (pos + i) % M


# ================================================================== ảnh minh hoạ

TITLE_H = 36                 # chiều cao dòng tiêu đề dưới mỗi ô ảnh
GAP = 8                      # khoảng cách giữa các ô


_fonts = {}


def font(size):
    """Font có dấu tiếng Việt (Arial/Segoe UI của Windows), dự phòng font mặc định của Pillow."""
    if size not in _fonts:
        _fonts[size] = None
        for f in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
            try:
                _fonts[size] = ImageFont.truetype(f, size)
                break
            except OSError:
                pass
        if _fonts[size] is None:
            _fonts[size] = ImageFont.load_default()
    return _fonts[size]


def rgb_color(c):
    b, g, r = PALETTE[c % len(PALETTE)]
    return r, g, b


def grid_shape(M):
    cols = M if M <= 3 else math.ceil(math.sqrt(M))
    return cols, math.ceil(M / cols)


def draw_boxes(im, dets, gt, names, conf, show_gt=True):
    """Vẽ lên ảnh PIL: khung nhãn thật (trắng viền đen) + hộp dự đoán có tên lớp và độ tin cậy."""
    d = ImageDraw.Draw(im)
    w, h = im.size
    lw = max(2, round(min(w, h) / 220))
    f = font(max(12, round(min(w, h) / 34)))
    if show_gt and gt:
        for g in gt:
            box = [g[0] * w, g[1] * h, g[2] * w, g[3] * h]
            d.rectangle(box, outline=(255, 255, 255), width=lw + 2)
            d.rectangle(box, outline=(0, 0, 0), width=max(1, lw - 1))
    for x1, y1, x2, y2, s, c in sorted(filt(dets, conf), key=lambda x: x[4]):
        col = rgb_color(c)
        d.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=col, width=lw)
        txt = f"{names[c] if c < len(names) else c} {s:.2f}"
        l, t, r, b = d.textbbox((0, 0), txt, font=f)
        tw, th = r - l + 6, b - t + 4
        tx = min(max(0.0, x1 * w), max(0.0, w - tw))
        ty = y1 * h - th if y1 * h - th >= 0 else y1 * h
        d.rectangle([tx, ty, tx + tw, ty + th], fill=col)
        fg = (0, 0, 0) if 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2] > 150 else (255, 255, 255)
        d.text((tx + 3 - l, ty + 2 - t), txt, fill=fg, font=f)


def render_grid(img_bgr, sample, headers, names, conf, tw, th, show_gt=True, bg=(255, 255, 255), fg=(0, 0, 0)):
    """Ghép ảnh của tất cả model thành lưới, mỗi ô tw×th (+ dòng tiêu đề); trả về ảnh PIL."""
    M = len(headers)
    cols, rows = grid_shape(M)
    H, W = img_bgr.shape[:2]
    k = min(tw / W, th / H)
    base = Image.fromarray(cv2.cvtColor(cv2.resize(img_bgr, (max(1, round(W * k)), max(1, round(H * k))),
                                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    out = Image.new("RGB", (cols * tw + (cols - 1) * GAP, rows * (th + TITLE_H) + (rows - 1) * GAP), bg)
    d = ImageDraw.Draw(out)
    gt = sample["gt"]
    for m, name in enumerate(headers):
        im = base.copy()
        draw_boxes(im, sample["dets"][m], gt, names, conf, show_gt)
        x0 = (m % cols) * (tw + GAP)
        y0 = (m // cols) * (th + TITLE_H + GAP)
        out.paste(im, (x0 + (tw - im.width) // 2, y0 + (th - im.height) // 2))
        dets = sorted_desc(filt(sample["dets"][m], conf))
        title = f"{name}: {len(dets)} đối tượng"
        if gt is not None:
            title += f" · đúng {sum(greedy_match(dets, gt, MATCH_IOU))}/{len(gt)} nhãn"
        d.text((x0 + tw // 2, y0 + th + TITLE_H // 2), title, fill=fg, font=font(min(22, max(15, tw // 40))), anchor="mm")
    return out


def side_by_side(img, sample, headers, names, conf, out_path, size=400):
    grid = render_grid(img, sample, headers, names, conf, size, size)
    imwrite(out_path, cv2.cvtColor(np.asarray(grid), cv2.COLOR_RGB2BGR))


def dpi_aware():
    """Windows: vẽ cửa sổ theo pixel thật để ảnh không bị mờ khi màn hình phóng to 125–150%."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass


def pick_folder(initial):
    """Hộp thoại chọn thư mục ảnh; trả về None nếu bấm Huỷ."""
    import tkinter as tk
    from tkinter import filedialog
    dpi_aware()
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    d = filedialog.askdirectory(title="Chọn thư mục ảnh cần nhận dạng", initialdir=initial, parent=root)
    root.destroy()
    return d or None


def show_viewer(samples, headers, names, conf, metrics, out_dir):
    """Cửa sổ xem kết quả: ảnh của các model đặt cạnh nhau, chuyển ảnh bằng ← → hoặc danh sách bên trái."""
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    N, M = len(samples), len(headers)
    cols, rows = grid_shape(M)
    st = dict(i=0, path=None, img=None, photo=None, job=None)

    dpi_aware()
    root = tk.Tk()
    root.title(f"Kết quả nhận dạng – {N} ảnh, {M} model")
    root.geometry("1280x800")
    try:
        root.state("zoomed")
    except tk.TclError:
        pass

    bar = ttk.Frame(root, padding=6)
    bar.pack(side="top", fill="x")
    ttk.Button(bar, text="◀ Trước", command=lambda: go(st["i"] - 1)).pack(side="left")
    ttk.Button(bar, text="Sau ▶", command=lambda: go(st["i"] + 1)).pack(side="left", padx=4)
    info = ttk.Label(bar, font=("Segoe UI", 11, "bold"))
    info.pack(side="left", padx=12)
    ttk.Button(bar, text="Mở thư mục kết quả", command=lambda: os.startfile(out_dir)).pack(side="right", padx=4)
    show_gt = tk.BooleanVar(value=True)
    ttk.Checkbutton(bar, text="Hiện nhãn thật (khung trắng)", variable=show_gt,
                    command=lambda: redraw()).pack(side="right", padx=8)
    conf_var = tk.DoubleVar(value=conf)
    ttk.Scale(bar, from_=0.05, to=0.95, variable=conf_var, length=200,
              command=lambda _: schedule()).pack(side="right")
    conf_lbl = ttk.Label(bar, width=20)
    conf_lbl.pack(side="right")

    if metrics:
        ttk.Label(root, padding=(6, 0, 6, 4), text="Toàn bộ thư mục –  " + "   |   ".join(
            f"{h}: P {pct(x['P'])} · R {pct(x['R'])} · mAP50 {pct(x['mAP50'])}" for h, x in zip(headers, metrics))
        ).pack(side="bottom", fill="x")
    legend = ttk.Frame(root, padding=(6, 2))
    legend.pack(side="bottom", fill="x")
    ttk.Label(legend, text="Màu theo lớp:").pack(side="left", padx=(0, 8))
    for c, n in enumerate(names):
        tk.Label(legend, text="■", fg="#%02x%02x%02x" % rgb_color(c), font=("Segoe UI", 14)).pack(side="left")
        ttk.Label(legend, text=n).pack(side="left", padx=(0, 12))

    side = ttk.Frame(root)
    side.pack(side="left", fill="y")
    lb = tk.Listbox(side, width=34, activestyle="none", exportselection=False)
    sb = ttk.Scrollbar(side, orient="vertical", command=lb.yview)
    lb.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    lb.pack(side="left", fill="y")
    for k, s in enumerate(samples):
        lb.insert("end", f"{k + 1:4d}. {s['name']}")
    lb.bind("<<ListboxSelect>>", lambda _: lb.curselection() and go(lb.curselection()[0]))

    canvas = tk.Canvas(root, bg="#1e1e1e", highlightthickness=0)
    canvas.pack(side="left", fill="both", expand=True)

    def redraw():
        st["job"] = None
        s = samples[st["i"]]
        if st["path"] != s["path"]:
            st["path"], st["img"] = s["path"], load_image(s["path"])
        c = round(conf_var.get(), 2)
        conf_lbl.config(text=f"Ngưỡng tin cậy {c:.2f}")
        lab = "không có nhãn" if s["gt"] is None else f"{len(s['gt'])} nhãn thật"
        info.config(text=f"Ảnh {st['i'] + 1}/{N}: {s['name']}  ({lab})")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        tw = (cw - 2 * GAP - (cols - 1) * GAP) // cols
        th = (ch - 2 * GAP - (rows - 1) * GAP) // rows - TITLE_H
        canvas.delete("all")
        if st["img"] is None or tw < 40 or th < 40:
            return
        grid = render_grid(st["img"], s, headers, names, c, tw, th, show_gt.get(),
                           bg=(30, 30, 30), fg=(235, 235, 235))
        st["photo"] = ImageTk.PhotoImage(grid)
        canvas.create_image(cw // 2, ch // 2, image=st["photo"])

    def schedule(_=None):
        if st["job"]:
            root.after_cancel(st["job"])
        st["job"] = root.after(60, redraw)

    def go(i):
        st["i"] = max(0, min(N - 1, i))
        lb.selection_clear(0, "end")
        lb.selection_set(st["i"])
        lb.see(st["i"])
        redraw()

    canvas.bind("<Configure>", schedule)
    for key, step in (("<Left>", -1), ("<Right>", 1), ("<Up>", -1), ("<Down>", 1), ("a", -1), ("d", 1)):
        root.bind(key, lambda e, k=step: (go(st["i"] + k), "break")[1])
    root.bind("<Home>", lambda e: go(0))
    root.bind("<End>", lambda e: go(N - 1))
    root.bind("<Escape>", lambda e: root.destroy())
    root.after(100, lambda: go(0))
    root.mainloop()


# ================================================================== chương trình chính

def list_dataset(data_dir):
    """Hỗ trợ: thư mục có images/ + labels/, chọn thẳng thư mục images/ (labels/ nằm cạnh),
    hoặc ảnh và .txt nằm chung một thư mục. Không có nhãn vẫn chạy, chỉ không tính độ chính xác."""
    img_dir = os.path.join(data_dir, "images") if os.path.isdir(os.path.join(data_dir, "images")) else data_dir
    lab_dir = os.path.join(os.path.dirname(os.path.normpath(img_dir)), "labels")
    if os.path.basename(os.path.normpath(img_dir)).lower() != "images" or not os.path.isdir(lab_dir):
        lab_dir = img_dir
    items = []
    for f in sorted(os.listdir(img_dir)):
        if f.lower().endswith(IMG_EXT) and not f.startswith("."):
            stem = os.path.splitext(f)[0]
            lp = os.path.join(lab_dir, stem + ".txt")
            items.append((os.path.join(img_dir, f), lp if os.path.exists(lp) else None))
    return items


def load_image(path):
    img = imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    sample = 1
    while max(w, h) / (sample * 2) >= MAX_SIDE:
        sample *= 2
    if sample > 1:
        img = cv2.resize(img, (w // sample, h // sample), interpolation=cv2.INTER_AREA)
    return img


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="So sánh nhiều model YOLO TFLite – giống app Android")
    ap.add_argument("--models", default=APP_MODELS if os.path.isdir(APP_MODELS) else os.path.join(here, "models"),
                    help="thư mục assets/models (chứa models.json và các thư mục model)")
    ap.add_argument("--data", default=None,
                    help="thư mục ảnh (có images/ và labels/, hoặc chỉ chứa ảnh); bỏ trống = mở hộp thoại chọn thư mục")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF, help="ngưỡng tin cậy cho P/R/F1 (mặc định 0.25)")
    ap.add_argument("--threads", type=int, default=4, help="số luồng CPU cho TFLite (app dùng 4)")
    ap.add_argument("--boot", type=int, default=BOOT_N, help="số lần bootstrap (0 = bỏ qua)")
    ap.add_argument("--max-images", type=int, default=40, help="số ảnh so sánh trực quan được lưu")
    ap.add_argument("--only", nargs="*", help="chỉ chạy các model có id này")
    ap.add_argument("--out", default=None, help="thư mục lưu kết quả")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ xem kết quả")
    args = ap.parse_args()
    if args.data is None:
        args.data = pick_folder(APP_DATA if os.path.isdir(APP_DATA) else here)
        if not args.data:
            sys.exit("Chưa chọn thư mục ảnh.")

    print(f"Thư mục model: {args.models}")
    print(f"Thư mục ảnh  : {args.data}")
    if not os.path.isdir(args.models):
        sys.exit("Không thấy thư mục model. Sửa --models hoặc APP_MODELS ở đầu file.")
    if not os.path.isdir(args.data):
        sys.exit("Không thấy thư mục ảnh. Sửa --data hoặc APP_DATA ở đầu file.")

    infos, default_id = find_models(args.models)
    if args.only:
        infos = [m for m in infos if m.id in args.only]
    if not infos:
        sys.exit("Không có model nào.")
    print("Nạp model:")
    dets_ = []
    for m in infos:
        d = Detector(m, args.threads)
        dets_.append(d)
        print(f"  - {m.short:12} {os.path.basename(m.model_path)}  input {d.input_desc()}  output {d.output_desc()}")
    M = len(dets_)
    base = next((i for i, d in enumerate(dets_) if d.info.id == default_id), 0)
    labels = dets_[0].labels
    headers = [d.info.short for d in dets_]

    items = list_dataset(args.data)
    if not items:
        sys.exit("Không có ảnh nào.")
    out_dir = args.out or os.path.join(here, "ket_qua_" + datetime.now().strftime("%Y%m%d_%H%M"))
    os.makedirs(os.path.join(out_dir, "anh"), exist_ok=True)

    # ------------------------------ chạy
    samples = []
    warmed = False
    t_start = time.time()
    for i, (ip, lp) in enumerate(items):
        img = load_image(ip)
        if img is None:
            print("  (không đọc được ảnh)", ip)
            continue
        if not warmed:
            for d in dets_:
                for _ in range(WARMUP):
                    d.detect(img, DEFAULT_CONF, EVAL_NMS_IOU)
            warmed = True
        gt = parse_yolo_labels(open(lp, encoding="utf-8", errors="ignore").read()) if lp else None
        s = dict(name=os.path.basename(ip), path=ip, gt=gt, dets=[None] * M, times=[None] * M)
        for k in range(M):
            m = run_order(i, k, M)
            _, pre, inf, post = dets_[m].detect(img, DEFAULT_CONF, EVAL_NMS_IOU)       # lần đo thời gian
            allb, _, _, _ = dets_[m].detect(img, MIN_CONF, EVAL_NMS_IOU)               # lần lấy hộp tính mAP
            s["times"][m] = (pre, inf, post)
            s["dets"][m] = allb
        samples.append(s)
        if len(samples) <= args.max_images:
            side_by_side(img, s, headers, labels, args.conf,
                         os.path.join(out_dir, "anh", f"{len(samples):03d}_{os.path.splitext(s['name'])[0][:40]}.jpg"))
        print(f"\r  Đã xử lý {i + 1}/{len(items)} ảnh", end="", flush=True)
    print(f"\n  Xong trong {time.time() - t_start:.0f} giây.")

    N = len(samples)
    labeled = sum(s["gt"] is not None for s in samples)
    NC = len(labels)
    for s in samples:
        if s["gt"]:
            NC = max(NC, max(g[5] for g in s["gt"]) + 1)
    names = [labels[c] if c < len(labels) else f"class_{c}" for c in range(NC)]

    # ------------------------------ báo cáo
    R = Report()
    R.add(f"BÁO CÁO SO SÁNH MODEL (MÁY TÍNH) – {datetime.now():%d/%m/%Y %H:%M}")
    R.add(f"Thiết bị: {platform.system()} {platform.release()} · {platform.processor() or platform.machine()} · Python {platform.python_version()}")
    R.add(f"Giao thức: cùng ảnh, cùng tiền xử lý (letterbox 114), CPU {args.threads} luồng, warm-up {WARMUP} lần/model, "
          f"thứ tự chạy xoay vòng; NMS IoU {EVAL_NMS_IOU}; mAP tính từ conf ≥ {MIN_CONF:.3f}; P/R/F1 tại conf đã chọn, "
          f"ghép cặp IoU {MATCH_IOU}; model gốc để so sánh: {headers[base]}")
    R.add(f"Thư mục ảnh: {args.data}")

    R.table("Thông tin model", headers, [
        ("Kích thước file", [f"{d.model_bytes / 1048576:.2f} MB" for d in dets_], None, 0),
        ("File model", [os.path.basename(d.info.model_path) for d in dets_], None, 0),
        ("Đầu vào", [d.input_desc() for d in dets_], None, 0),
        ("Đầu ra", [d.output_desc() for d in dets_], None, 0),
        ("Số anchor", [str(d.num_anchors) for d in dets_], None, 0),
        ("Số lớp", [str(len(d.labels)) for d in dets_], None, 0),
    ])
    R.add(f"Số ảnh: {N} (có nhãn: {labeled}) · Ngưỡng tin cậy: {args.conf:.2f}")

    tm = []
    for m in range(M):
        T = np.array([s["times"][m] for s in samples])
        tot = T.sum(1)
        tm.append(dict(pre=T[:, 0].mean(), inf=T[:, 1].mean(), post=T[:, 2].mean(), tot=tot.mean(),
                       inf_min=T[:, 1].min(), inf_max=T[:, 1].max(), inf_med=float(np.median(T[:, 1])),
                       tot_med=float(np.median(tot))))
    R.table(f"Tốc độ trung bình / ảnh ({N} ảnh)", headers, speed_rows(tm, M))

    total = [sum(len(filt(s["dets"][m], args.conf)) for s in samples) for m in range(M)]
    confs = [[d[4] for s in samples for d in filt(s["dets"][m], args.conf)] for m in range(M)]
    withd = [sum(1 for s in samples if filt(s["dets"][m], args.conf)) for m in range(M)]
    avgc = [float(np.mean(c)) if c else 0.0 for c in confs]
    R.table(f"Kết quả nhận dạng (conf ≥ {args.conf:.2f})", headers, [
        ("Tổng số đối tượng", [str(x) for x in total], None, 0),
        ("TB đối tượng / ảnh", [f"{x / N:.2f}" for x in total], None, 0),
        ("Độ tin cậy TB", [f"{x:.3f}" for x in avgc], avgc, 1),
        ("Ảnh có phát hiện", [f"{x}/{N}" for x in withd], None, 0),
    ])

    metrics = []
    boot = None
    if labeled:
        aps50 = []
        for m in range(M):
            r = prf(samples, m, args.conf, MATCH_IOU)
            ap50 = ap_per_class(samples, m, NC, THRS[0])
            r.update(mAP50=nanmean(ap50), mAP5095=map5095(samples, m, NC))
            metrics.append(r)
            aps50.append(ap50)
        R.table(f"Độ chính xác so với nhãn ({labeled} ảnh, IoU 0.5)", headers, [
            ("Precision", [pct(x["P"]) for x in metrics], [x["P"] for x in metrics], 1),
            ("Recall", [pct(x["R"]) for x in metrics], [x["R"] for x in metrics], 1),
            ("F1-score", [pct(x["F1"]) for x in metrics], [x["F1"] for x in metrics], 1),
            ("mAP@0.5", [pct(x["mAP50"]) for x in metrics], [x["mAP50"] for x in metrics], 1),
            ("mAP@0.5:0.95", [pct(x["mAP5095"]) for x in metrics], [x["mAP5095"] for x in metrics], 1),
            ("TP / FP / FN", [f"{x['tp']} / {x['fp']} / {x['fn']}" for x in metrics], None, 0),
        ])
        ngt = gt_per_class(samples, NC)
        R.table("AP@0.5 theo lớp (số nhãn thật)", headers,
                [(f"{names[c]} ({ngt[c]})", [pct(aps50[m][c]) for m in range(M)], [aps50[m][c] for m in range(M)], 1)
                 for c in range(NC) if ngt[c] > 0])
        if args.boot > 0 and M >= 1:
            print(f"Đang tính khoảng tin cậy 95% (bootstrap {args.boot} lần)…")
            boot = bootstrap(samples, M, NC, base, args.boot)
            R.table(f"Khoảng tin cậy 95% (bootstrap {boot['B']} lần theo ảnh)", headers, [
                ("mAP@0.5 [KTC 95%]", [f"{pct(metrics[m]['mAP50'])} [{boot['ci50'][m][0] * 100:.1f}–{boot['ci50'][m][1] * 100:.1f}]" for m in range(M)], None, 0),
                ("mAP@0.5:0.95 [KTC 95%]", [f"{pct(metrics[m]['mAP5095'])} [{boot['ci95'][m][0] * 100:.1f}–{boot['ci95'][m][1] * 100:.1f}]" for m in range(M)], None, 0),
            ])

            def diff(d, p):
                return f"{d[0] * 100:+.1f} [{d[1] * 100:+.1f}; {d[2] * 100:+.1f}] p={p:.2f}"

            def verdict(d):
                return "TỐT HƠN (có ý nghĩa)" if d[1] > 0 else ("KÉM HƠN (có ý nghĩa)" if d[2] < 0 else "chưa khác biệt có ý nghĩa")

            R.table(f"Chênh lệch so với {headers[base]} (ghép cặp trên cùng ảnh)", headers, [
                ("Δ mAP@0.5", ["(gốc)" if m == base else diff(boot["d50"][m], boot["p50"][m]) for m in range(M)], None, 0),
                ("Δ mAP@0.5:0.95", ["(gốc)" if m == base else diff(boot["d95"][m], boot["p95"][m]) for m in range(M)], None, 0),
                ("Kết luận (mAP@0.5:0.95)", ["–" if m == base else verdict(boot["d95"][m]) for m in range(M)], None, 0),
            ])
    else:
        per = [[sum(1 for s in samples for d in filt(s["dets"][m], args.conf) if d[5] == c) for m in range(M)] for c in range(NC)]
        R.table("Số đối tượng theo lớp", headers, [(names[c], [str(x) for x in per[c]], None, 0) for c in range(NC)])

    if M >= 2:
        R.add("")
        R.add("== Độ trùng khớp giữa các model ==")
        for a in range(M):
            for b in range(a + 1, M):
                R.add(f"{headers[a]} ↔ {headers[b]}: {pct(agreement(samples, a, b, args.conf))} đối tượng trùng nhau (cùng lớp, IoU ≥ 0.5)")

    # ------------------------------ kết luận
    R.add("")
    R.add("KẾT LUẬN")
    rep = [x["tot_med"] for x in tm]
    fast, slow = min(rep), max(rep)
    if M >= 2:
        if (slow - fast) / slow < 0.03:
            R.add("• Tốc độ TƯƠNG ĐƯƠNG (chênh < 3%, nằm trong sai số đo): "
                  + ", ".join(f"{headers[m]} {rep[m]:.1f} ms" for m in range(M)) + ".")
        else:
            f = int(np.argmin(rep))
            for m in range(M):
                if m != f:
                    R.add(f"• {headers[f]} nhanh hơn {headers[m]} {(rep[m] - fast) / rep[m] * 100:.0f}% ({fast:.1f} so với {rep[m]:.1f} ms/ảnh).")
    if metrics and M >= 2:
        def best(k):
            return int(np.nanargmax([x[k] for x in metrics]))
        R.add(f"• mAP@0.5 cao nhất: {headers[best('mAP50')]} ({pct(metrics[best('mAP50')]['mAP50'])}).")
        R.add(f"• mAP@0.5:0.95 cao nhất: {headers[best('mAP5095')]} ({pct(metrics[best('mAP5095')]['mAP5095'])}) – phản ánh độ khít của hộp.")
        R.add(f"• Recall cao nhất: {headers[best('R')]} (ít bỏ sót hơn); Precision cao nhất: {headers[best('P')]} (ít báo nhầm hơn); "
              f"F1 tốt nhất: {headers[best('F1')]}.")
        if boot:
            R.add(f"• Kiểm định so với {headers[base]} (bootstrap {boot['B']} lần, ghép cặp trên cùng ảnh):")
            sig = []
            for m in range(M):
                if m == base:
                    continue
                d = boot["d95"][m]
                v = "TỐT HƠN (có ý nghĩa)" if d[1] > 0 else ("KÉM HƠN (có ý nghĩa)" if d[2] < 0 else "chưa khác biệt có ý nghĩa")
                R.add(f"   – {headers[m]}: Δ mAP@0.5:0.95 = {d[0] * 100:+.1f} [{d[1] * 100:+.1f}; {d[2] * 100:+.1f}] p={boot['p95'][m]:.2f} → {v}")
                if d[1] > 0:
                    sig.append(headers[m])
            R.add(f"⇒ Tốt hơn {headers[base]} có ý nghĩa thống kê (95%): {', '.join(sig)}." if sig else
                  f"⇒ Chưa model nào hơn {headers[base]} một cách có ý nghĩa thống kê trên tập ảnh này; chênh lệch có thể do ngẫu nhiên.")
        if labeled < 30:
            R.add(f"(Lưu ý: mới có {labeled} ảnh có nhãn – nên dùng ≥ 100 ảnh để kết luận tin cậy.)")

    # ------------------------------ lưu file
    R.save(os.path.join(out_dir, "bao_cao.txt"))
    with open(os.path.join(out_dir, "chi_so.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "file", "P", "R", "F1", "mAP50", "mAP50_95", "TP", "FP", "FN",
                    "mAP50_KTC_thap", "mAP50_KTC_cao", "mAP50_95_KTC_thap", "mAP50_95_KTC_cao",
                    "delta_mAP50_95_so_voi_goc", "p_value", "tong_ms_trung_vi", "suy_luan_ms_trung_vi", "FPS"])
        for m in range(M):
            x = metrics[m] if metrics else {}
            row = [headers[m], os.path.basename(dets_[m].info.model_path)]
            row += [round(x.get(k, float("nan")) * 100, 2) for k in ("P", "R", "F1", "mAP50", "mAP5095")] if x else [""] * 5
            row += [x.get("tp", ""), x.get("fp", ""), x.get("fn", "")]
            if boot:
                row += [round(boot["ci50"][m][0] * 100, 2), round(boot["ci50"][m][1] * 100, 2),
                        round(boot["ci95"][m][0] * 100, 2), round(boot["ci95"][m][1] * 100, 2),
                        round(boot["d95"][m][0] * 100, 2), round(boot["p95"][m], 3)]
            else:
                row += [""] * 6
            row += [round(tm[m]["tot_med"], 2), round(tm[m]["inf_med"], 2), round(1000 / max(1e-3, tm[m]["tot_med"]), 1)]
            w.writerow(row)
    if metrics:
        with open(os.path.join(out_dir, "ap_theo_lop.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["lop", "so_nhan"] + [f"AP50_{h}" for h in headers])
            ngt = gt_per_class(samples, NC)
            for c in range(NC):
                w.writerow([names[c], ngt[c]] + [round(aps50[m][c] * 100, 2) if not np.isnan(aps50[m][c]) else "" for m in range(M)])
    with open(os.path.join(out_dir, "du_doan_tung_anh.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["anh", "model", "lop", "conf", "x1", "y1", "x2", "y2"])
        for s in samples:
            for m in range(M):
                for d in filt(s["dets"][m], args.conf):
                    w.writerow([s["name"], headers[m], names[d[5]] if d[5] < NC else d[5], round(d[4], 4)] + [round(v, 5) for v in d[:4]])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if metrics:
            keys = [("P", "Precision"), ("R", "Recall"), ("F1", "F1"), ("mAP50", "mAP@0.5"), ("mAP5095", "mAP@0.5:0.95")]
            x = np.arange(len(keys))
            wd = 0.8 / M
            fig, ax = plt.subplots(figsize=(10, 4.2))
            for m in range(M):
                vals = [metrics[m][k] * 100 for k, _ in keys]
                bars = ax.bar(x + m * wd - 0.4 + wd / 2, vals, wd, label=headers[m])
                for b_, v in zip(bars, vals):
                    ax.text(b_.get_x() + b_.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels([n for _, n in keys])
            ax.set_ylabel("%")
            ax.set_ylim(0, 100)
            ax.legend(ncol=M, fontsize=8)
            ax.set_title(f"So sánh {M} model trên {labeled} ảnh có nhãn (conf ≥ {args.conf:.2f})")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "bieu_do.png"), dpi=150)
            plt.close(fig)
    except ImportError:
        pass

    print(f"\nĐã lưu kết quả vào: {out_dir}")
    if not args.no_show and samples:
        print("Đang mở cửa sổ xem kết quả (← → để chuyển ảnh, Esc để đóng)…")
        show_viewer(samples, headers, names, args.conf, metrics, out_dir)


if __name__ == "__main__":
    main()
