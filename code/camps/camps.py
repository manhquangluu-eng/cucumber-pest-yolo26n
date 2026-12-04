#!/usr/bin/env python3
"""
CAMPS - Context-Aware Multi-Source Pest Synthesis (ban single-source cho 2 ngay)

Sinh anh tong hop cho tap TRAIN cua mot dataset YOLO bang cach cat con sau (mat na SAM)
roi dan len vung la cua anh nen theo ngu canh. Tap val/test KHONG bi dong toi.

Thanh phan (bat/tat de lam ablation):
  [2] leaf    : chi dan len vung la (mat na ExG + Otsu)
  [3] scale   : kich thuoc lay mau theo phan bo kich thuoc that cua tung lop
  [4] harm    : hoa hop anh sang theo ngu canh (LAB, nguon -> dich) + lam mem vien
  [5] balance : uu tien lop hiem (p ~ n_c^-alpha)

Preset:
  --preset camps : bat ca 4 thanh phan  (phuong phap de xuat)
  --preset cp    : tat ca 4 thanh phan  (mo phong Copy-Paste goc: vi tri/ty le ngau nhien, dan cung)

Vi du:
  python camps.py stats --data data.yaml
  python camps.py gen --data data.yaml --out synth/camps --preset camps --ratio 1.0
  python camps.py gen --data data.yaml --out synth/cp    --preset cp    --ratio 1.0
  python camps.py gen --data data.yaml --out synth/abl_leaf --preset cp --leaf
"""
import argparse
import json
import math
import os
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from ultralytics.data.utils import check_det_dataset, exif_size, img2label_paths

try:
    from ultralytics.utils import TQDM as tqdm
except ImportError:  # phien ban Ultralytics cu
    from tqdm import tqdm

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------------------------------------------------------- I/O helpers
def imread(p):
    """Doc anh an toan voi duong dan co dau/Unicode (Windows)."""
    data = np.fromfile(str(p), dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"Khong doc duoc anh: {p}")
    return im


def imwrite(p, im, quality=95):
    ok, buf = cv2.imencode(Path(p).suffix or ".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"Khong ghi duoc anh: {p}")
    buf.tofile(str(p))


def names_list(data):
    n = data["names"]
    return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)


def split_entries(entry):
    if entry is None:
        return []
    return [str(e) for e in entry] if isinstance(entry, (list, tuple)) else [str(entry)]


def list_images(entries):
    files = []
    for e in split_entries(entries):
        p = Path(e)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)
        elif p.suffix == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    q = Path(line)
                    files.append(q if q.is_absolute() else (p.parent / q).resolve())
        else:
            raise ValueError(f"Khong ho tro muc split: {e}")
    return files


def read_labels(img_path):
    """Tra ve mang (n,5): cls cx cy w h (chuan hoa). Ho tro ca nhan polygon (lay bbox)."""
    lp = Path(img2label_paths([str(img_path)])[0])
    if not lp.exists():
        return np.zeros((0, 5), np.float32)
    rows = []
    for line in lp.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c = int(float(v[0]))
        if len(v) == 5:
            rows.append([c] + [float(x) for x in v[1:5]])
        else:  # polygon -> bbox
            xy = np.array(v[1:], np.float32).reshape(-1, 2)
            x1, y1 = xy.min(0)
            x2, y2 = xy.max(0)
            rows.append([c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    return np.array(rows, np.float32).reshape(-1, 5)


def yolo_to_xyxy(lab, w, h):
    cx, cy, bw, bh = lab[:, 1] * w, lab[:, 2] * h, lab[:, 3] * w, lab[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


# ----------------------------------------------------------------------------- stats
def cmd_stats(args):
    data = check_det_dataset(args.data)
    names = names_list(data)
    print(f"Lop ({len(names)}): {names}")
    for split in ("train", "val", "test"):
        imgs = list_images(data.get(split))
        if not imgs:
            print(f"\n[{split}] KHONG CO. ({'Nen tao tap test truoc khi train!' if split == 'test' else ''})")
            continue
        cnt = np.zeros(len(names), int)
        buckets = np.zeros((len(names), 3), int)  # small/medium/large o kich thuoc dau vao mo hinh
        rel = [[] for _ in names]
        empty = 0
        for p in imgs:
            lab = read_labels(p)
            if len(lab) == 0:
                empty += 1
                continue
            w, h = exif_size(Image.open(p))
            s = args.imgsz / max(w, h)
            for c, cx, cy, bw, bh in lab:
                c = int(c)
                cnt[c] += 1
                area = (bw * w * s) * (bh * h * s)
                buckets[c, 0 if area < 32**2 else 1 if area < 96**2 else 2] += 1
                rel[c].append(math.sqrt(bw * bh))
        print(f"\n[{split}] {len(imgs)} anh ({empty} anh khong co nhan), {cnt.sum()} doi tuong")
        print(f"  {'lop':<22}{'so luong':>9}{'nho':>7}{'vua':>7}{'lon':>7}{'kich thuoc tuong doi (median)':>32}")
        for c, n in enumerate(names):
            med = f"{np.median(rel[c]):.3f}" if rel[c] else "-"
            print(f"  {n:<22}{cnt[c]:>9}{buckets[c,0]:>7}{buckets[c,1]:>7}{buckets[c,2]:>7}{med:>32}")
    print(f"\n(nho/vua/lon theo chuan COCO, tinh o kich thuoc anh dau vao mo hinh imgsz={args.imgsz})")


# ----------------------------------------------------------------------------- [1] instance bank
def build_bank(train_imgs, nc, mask_mode, sam_model, device, pad=0.25, min_side=4, chunk=16):
    """Cat moi doi tuong trong tap train thanh mot mau (patch BGR + alpha + thong ke ngu canh)."""
    sam = None
    if mask_mode == "sam":
        from ultralytics import SAM

        sam = SAM(sam_model)
    bank = {c: [] for c in range(nc)}
    rel_sizes = {c: [] for c in range(nc)}
    n_fallback = 0
    for p in tqdm(train_imgs, desc="[1] Tao kho mau sau"):
        lab = read_labels(p)
        if len(lab) == 0:
            continue
        im = imread(p)
        H, W = im.shape[:2]
        boxes = yolo_to_xyxy(lab, W, H)
        for (c, *_), b in zip(lab, boxes):
            rel_sizes[int(c)].append(math.sqrt(max(b[2] - b[0], 1) * max(b[3] - b[1], 1)) / math.sqrt(W * H))
        keep = [i for i, b in enumerate(boxes) if min(b[2] - b[0], b[3] - b[1]) >= min_side]
        masks = {}
        if sam is not None and keep:
            for k0 in range(0, len(keep), chunk):
                ids = keep[k0 : k0 + chunk]
                res = sam(im, bboxes=boxes[ids].tolist(), verbose=False, device=device)
                if res and res[0].masks is not None:
                    md = res[0].masks.data.cpu().numpy().astype(bool)
                    for j, i in enumerate(ids):
                        if j < len(md):
                            masks[i] = md[j]
        for i in keep:
            c = int(lab[i, 0])
            x1, y1, x2, y2 = boxes[i]
            bw, bh = x2 - x1, y2 - y1
            px, py = bw * pad, bh * pad
            X1, Y1 = int(max(0, math.floor(x1 - px))), int(max(0, math.floor(y1 - py)))
            X2, Y2 = int(min(W, math.ceil(x2 + px))), int(min(H, math.ceil(y2 + py)))
            patch = im[Y1:Y2, X1:X2].copy()
            if patch.size == 0:
                continue
            # vung bbox trong toa do patch
            bx1, by1 = int(round(x1 - X1)), int(round(y1 - Y1))
            bx2, by2 = int(round(x2 - X1)), int(round(y2 - Y1))
            box_area = max(1, (bx2 - bx1) * (by2 - by1))
            m = None
            if i in masks:
                mm = masks[i][Y1:Y2, X1:X2].copy()
                inside = np.zeros_like(mm)
                inside[max(0, by1 - 1) : by2 + 1, max(0, bx1 - 1) : bx2 + 1] = True
                mm &= inside
                ratio = mm.sum() / box_area
                if 0.15 <= ratio <= 1.05:
                    m = mm
            fallback = m is None and mask_mode == "sam"
            if m is None:  # du phong: elip noi tiep bbox
                n_fallback += mask_mode == "sam"
                m = np.zeros(patch.shape[:2], np.uint8)
                ctr = (int(round((bx1 + bx2) / 2)), int(round((by1 + by2) / 2)))
                axes = (max(1, int(round((bx2 - bx1) * 0.475))), max(1, int(round((by2 - by1) * 0.475))))
                cv2.ellipse(m, ctr, axes, 0, 0, 360, 1, -1)
                m = m.astype(bool)
            ctx = ~m
            lab_p = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            cpx = lab_p[ctx.reshape(-1)] if ctx.sum() >= 16 else lab_p
            bank[c].append(
                dict(
                    patch=patch,
                    alpha=(m.astype(np.uint8) * 255),
                    size=math.sqrt(box_area),
                    ctx_mu=cpx.mean(0),
                    ctx_sd=cpx.std(0) + 1e-3,
                    src=str(p),
                    fallback=bool(fallback),
                )
            )
    total = sum(len(v) for v in bank.values())
    if mask_mode == "sam":
        print(f"  Kho mau: {total} mau; {n_fallback} mau SAM that bai -> dung mat na elip du phong")
    return bank, rel_sizes


def instance_contrast(inst):
    """Do tuong phan mau (LAB) giua con sau va vung nen sat quanh no. Thap = mau co the chi la mieng la/nen."""
    a = inst["alpha"] > 127
    if a.sum() < 4:
        return 0.0
    k = max(3, int(round(0.15 * math.sqrt(a.sum()))) | 1)
    ring = cv2.dilate(a.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~a
    if ring.sum() < 4:
        return 0.0
    lab = cv2.cvtColor(inst["patch"], cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[a].mean(0) - lab[ring].mean(0)))


def filter_bank(bank, names, drop_fallback, min_contrast):
    if not drop_fallback and min_contrast <= 0:
        return bank
    out = {}
    print("[1b] Loc chat luong kho mau (bo mau SAM that bai / mau khong noi bat so voi nen):")
    for c, lst in bank.items():
        keep = [i for i in lst if not (drop_fallback and i.get("fallback", False)) and (min_contrast <= 0 or instance_contrast(i) >= min_contrast)]
        out[c] = keep
        print(f"    {names[c]:<24} {len(lst):>5} -> {len(keep):>5}")
    return out


# ----------------------------------------------------------------------------- [2] leaf mask
def leaf_mask(im, lo=0.02, hi=0.10):
    """Mat na la bang chi so xanh ExG = 2g - r - b (toa do mau chuan hoa) + Otsu (co chan nguong)."""
    f = im.astype(np.float32)
    s = f.sum(2) + 1e-6
    b, g, r = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    exg = 2 * g - r - b  # [-1, 2]
    exg8 = np.clip((exg + 1) / 3 * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(exg8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(t / 255 * 3 - 1, lo, hi))
    m = ((exg > thr) & (s > 90)).astype(np.uint8)
    k = max(3, int(round(min(im.shape[:2]) * 0.01)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    return m.astype(bool)


# ----------------------------------------------------------------------------- [4] harmonization
def harmonize(patch, inst, bg_ctx, strength_l=1.0, strength_ab=0.5):
    """Chuyen anh sang tu ngu canh nguon (quanh con sau goc) sang ngu canh dich (vung la noi dan).
    Giu nguyen mau sac cua con sau SO VOI nen cua no -> khong bien sau thanh mau la."""
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    bl = cv2.cvtColor(bg_ctx, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    mu_t, sd_t = bl.mean(0), bl.std(0) + 1e-3
    mu_s, sd_s = inst["ctx_mu"], inst["ctx_sd"]
    st = np.array([strength_l, strength_ab, strength_ab], np.float32)
    ratio = np.clip(sd_t / sd_s, 0.75, 1.33)
    out = (lab - mu_s) * (1 + st * (ratio - 1)) + mu_s + st * (mu_t - mu_s)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


# ----------------------------------------------------------------------------- generation
def transform_instance(inst, factor, rng):
    patch, alpha = inst["patch"], inst["alpha"]
    if rng.random() < 0.5:
        patch, alpha = patch[:, ::-1], alpha[:, ::-1]
    if rng.random() < 0.5:
        patch, alpha = patch[::-1], alpha[::-1]
    k = rng.randrange(4)
    patch, alpha = np.rot90(patch, k), np.rot90(alpha, k)
    h, w = patch.shape[:2]
    nh, nw = max(2, int(round(h * factor))), max(2, int(round(w * factor)))
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    patch = cv2.resize(np.ascontiguousarray(patch), (nw, nh), interpolation=interp)
    alpha = cv2.resize(np.ascontiguousarray(alpha), (nw, nh), interpolation=cv2.INTER_LINEAR)
    return patch, alpha


def inter_area(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def cmd_gen(args):
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    cfg = dict(leaf=True, scale=True, harm=True, balance=True) if args.preset == "camps" else dict(leaf=False, scale=False, harm=False, balance=False)
    for k in cfg:  # cac co --leaf/--no-leaf ... ghi de preset
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    print(f"Cau hinh: preset={args.preset} -> {cfg}, ratio={args.ratio}, kmax={args.kmax}, alpha={args.alpha}")

    data = check_det_dataset(args.data)
    names = names_list(data)
    nc = len(names)
    train_imgs = list_images(data["train"])
    if not split_entries(data.get("test")):
        print("CANH BAO: data.yaml khong co tap 'test'. Nen tao tap test co dinh truoc khi so sanh.")
    out = Path(args.out).resolve()
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(parents=True, exist_ok=True)

    cache = Path(args.bank_cache) if args.bank_cache else None
    if cache is not None and cache.exists():
        import pickle

        bank, rel_sizes = pickle.loads(cache.read_bytes())
        print(f"[1] Dung lai kho mau da luu: {cache}")
    else:
        bank, rel_sizes = build_bank(train_imgs, nc, args.mask, args.sam_model, args.device)
        if cache is not None:
            import pickle

            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps((bank, rel_sizes)))
    bank = filter_bank(bank, names, args.drop_fallback, args.min_contrast)
    classes = [c for c in range(nc) if bank[c]]
    if not classes:
        raise SystemExit("Kho mau rong - kiem tra nhan cua tap train.")
    n_inst = np.array([len(bank[c]) for c in classes], np.float64)
    p_cls = n_inst ** (-args.alpha) if cfg["balance"] else n_inst.copy()
    p_cls /= p_cls.sum()
    print("Xac suat chon lop: " + ", ".join(f"{names[c]}={p:.2f}" for c, p in zip(classes, p_cls)))

    n_out = int(round(args.ratio * len(train_imgs)))
    order = []
    while len(order) < n_out:
        perm = list(range(len(train_imgs)))
        rng.shuffle(perm)
        order += perm
    order = order[:n_out]

    pasted_total, failed_total, n_leaf_fallback = 0, 0, 0
    cls_pasted = np.zeros(nc, int)
    n_bg_skipped = 0
    for oi, bi in enumerate(tqdm(order, desc="Sinh anh tong hop")):
        bg_path = train_imgs[bi]
        bg = imread(bg_path)
        if cfg["leaf"] and args.skip_no_leaf:
            for _try in range(30):  # chon anh nen khac neu anh nay gan nhu khong co la
                if leaf_mask(bg).mean() >= args.min_leaf:
                    break
                n_bg_skipped += 1
                bg_path = train_imgs[rng.randrange(len(train_imgs))]
                bg = imread(bg_path)
        H, W = bg.shape[:2]
        lab = read_labels(bg_path)
        boxes = [list(b) for b in yolo_to_xyxy(lab, W, H)] if len(lab) else []
        out_rows = [f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}" for r in lab]

        leaf = None
        if cfg["leaf"]:
            leaf = leaf_mask(bg)
            if leaf.mean() < max(0.05, args.min_leaf if args.skip_no_leaf else 0.05):  # gan nhu khong co la
                leaf, n_leaf_fallback = None, n_leaf_fallback + 1
        leaf_idx = np.flatnonzero(leaf) if leaf is not None else None

        k = rng.randint(1, args.kmax)
        img = bg.astype(np.float32)
        for _ in range(k):
            c = classes[np.random.choice(len(classes), p=p_cls)]
            inst = bank[c][rng.randrange(len(bank[c]))]
            if cfg["scale"] and args.small_frac > 0 and rng.random() < args.small_frac:
                # nhan manh SAU NHO: canh doi tuong (o kich thuoc dau vao mo hinh) lay trong khoang small-range
                lo, hi = args.small_range
                target = rng.uniform(lo, hi) * max(W, H) / args.imgsz
                factor = target / inst["size"]
            elif cfg["scale"]:
                target = rng.choice(rel_sizes[c]) * math.sqrt(W * H) * rng.uniform(0.85, 1.15)
                factor = target / inst["size"]
            else:
                factor = rng.uniform(0.5, 2.0)  # large-scale jitter kieu Copy-Paste goc
            factor = max(factor, args.min_px / max(1.0, inst["size"]))
            factor = min(factor, 0.3 * min(H, W) / max(inst["patch"].shape[:2]))
            patch, alpha = transform_instance(inst, factor, rng)
            ph, pw = patch.shape[:2]
            if ph >= H or pw >= W:
                failed_total += 1
                continue
            a_bin = alpha > 127
            if a_bin.sum() < 4:
                failed_total += 1
                continue
            ys, xs = np.nonzero(a_bin)
            tb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)  # bbox chat trong patch
            placed = None
            for _t in range(args.tries):
                if leaf_idx is not None:
                    idx = leaf_idx[np.random.randint(len(leaf_idx))]
                    cy, cx = divmod(int(idx), W)
                else:
                    cx, cy = rng.randrange(W), rng.randrange(H)
                x0 = int(np.clip(cx - pw // 2, 0, W - pw))
                y0 = int(np.clip(cy - ph // 2, 0, H - ph))
                nb = (x0 + tb[0], y0 + tb[1], x0 + tb[2], y0 + tb[3])
                if leaf is not None:
                    on_leaf = leaf[y0 : y0 + ph, x0 : x0 + pw][a_bin].mean()
                    if on_leaf < 0.7:
                        continue
                na = (nb[2] - nb[0]) * (nb[3] - nb[1])
                ok = True
                for b in boxes:
                    ia = inter_area(nb, b)
                    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                    if ia / ba > 0.3 or ia / max(1e-6, na) > 0.3:
                        ok = False
                        break
                if ok:
                    placed = (x0, y0, nb)
                    break
            if placed is None:
                failed_total += 1
                continue
            x0, y0, nb = placed
            if cfg["harm"]:
                m = max(ph, pw) // 2
                cy0, cy1 = max(0, y0 - m), min(H, y0 + ph + m)
                cx0, cx1 = max(0, x0 - m), min(W, x0 + pw + m)
                patch = harmonize(patch, inst, bg[cy0:cy1, cx0:cx1])
                sig = max(0.5, 0.03 * min(ph, pw))
                a = cv2.GaussianBlur(alpha.astype(np.float32) / 255.0, (0, 0), sig)
            else:
                a = a_bin.astype(np.float32)  # dan cung, khong lam mem vien
            a = a[..., None]
            roi = img[y0 : y0 + ph, x0 : x0 + pw]
            img[y0 : y0 + ph, x0 : x0 + pw] = roi * (1 - a) + patch.astype(np.float32) * a
            boxes.append(list(nb))
            bw, bh = (nb[2] - nb[0]) / W, (nb[3] - nb[1]) / H
            out_rows.append(f"{c} {(nb[0] + nb[2]) / 2 / W:.6f} {(nb[1] + nb[3]) / 2 / H:.6f} {bw:.6f} {bh:.6f}")
            pasted_total += 1
            cls_pasted[c] += 1

        img = np.clip(img, 0, 255).astype(np.uint8)
        stem = f"{args.prefix}_{oi:06d}"
        imwrite(out / "images" / f"{stem}.jpg", img)
        (out / "labels" / f"{stem}.txt").write_text("\n".join(out_rows) + ("\n" if out_rows else ""), encoding="utf-8")
        if oi < args.n_preview:
            vis = img.copy()
            n_orig = len(lab)
            for j, b in enumerate(boxes):
                col = (0, 255, 0) if j < n_orig else (0, 0, 255)
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, max(1, W // 400))
            imwrite(out / "preview" / f"{stem}.jpg", vis)

    # data.yaml moi: train = train goc + anh tong hop ; val/test giu nguyen.
    # Duong dan TUONG DOI so voi thu muc out -> chep ca thu muc du an sang Colab van chay duoc.
    def rel(x):
        try:
            return Path(os.path.relpath(x, out)).as_posix()
        except ValueError:  # khac o dia tren Windows
            return str(x)

    new_yaml = {
        "train": [rel(e) for e in split_entries(data["train"])] + ["images"],
        "val": [rel(e) for e in split_entries(data["val"])],
        "names": {i: n for i, n in enumerate(names)},
    }
    if split_entries(data.get("test")):
        new_yaml["test"] = [rel(e) for e in split_entries(data["test"])]
    for k in ("val", "test"):
        if k in new_yaml and len(new_yaml[k]) == 1:
            new_yaml[k] = new_yaml[k][0]
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(new_yaml, f, allow_unicode=True, sort_keys=False)
    meta = dict(
        preset=args.preset,
        components=cfg,
        ratio=args.ratio,
        kmax=args.kmax,
        alpha=args.alpha,
        small_frac=args.small_frac,
        small_range=list(args.small_range),
        seed=args.seed,
        mask=args.mask,
        n_train_real=len(train_imgs),
        n_synth=n_out,
        pasted=int(pasted_total),
        failed_placements=int(failed_total),
        images_without_leaf=int(n_leaf_fallback),
        backgrounds_skipped_no_leaf=int(n_bg_skipped),
        drop_fallback=bool(args.drop_fallback),
        min_contrast=args.min_contrast,
        min_leaf=args.min_leaf,
        skip_no_leaf=bool(args.skip_no_leaf),
        pasted_per_class={names[c]: int(cls_pasted[c]) for c in range(nc)},
        bank_per_class={names[c]: len(bank[c]) for c in range(nc)},
    )
    (out / "camps_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nXong. Train bang: {out / 'data.yaml'}\nXem anh mau (do = sau duoc dan): {out / 'preview'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats", help="Thong ke so luong lop va kich thuoc doi tuong")
    s.add_argument("--data", required=True)
    s.add_argument("--imgsz", type=int, default=640)
    g = sub.add_parser("gen", help="Sinh anh tong hop cho tap train")
    g.add_argument("--data", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--preset", choices=["camps", "cp"], default="camps")
    for k in ("leaf", "scale", "harm", "balance"):
        g.add_argument(f"--{k}", dest=k, action="store_true", default=None)
        g.add_argument(f"--no-{k}", dest=k, action="store_false")
    g.add_argument("--ratio", type=float, default=1.0, help="so anh tong hop / so anh train that")
    g.add_argument("--kmax", type=int, default=3, help="so con sau dan toi da moi anh")
    g.add_argument("--alpha", type=float, default=0.5, help="muc uu tien lop hiem (0 = khong)")
    g.add_argument("--mask", choices=["sam", "ellipse"], default="sam")
    g.add_argument("--sam-model", default="mobile_sam.pt")
    g.add_argument("--device", default=None, help="vd: 0 hoac cpu")
    g.add_argument("--min-px", type=float, default=6.0)
    g.add_argument("--small-frac", type=float, default=0.0, help="ty le mau duoc thu nho thanh sau nho (0 = tat)")
    g.add_argument("--small-range", type=float, nargs=2, default=[8.0, 30.0], help="canh sau nho (pixel o imgsz)")
    g.add_argument("--imgsz", type=int, default=640, help="kich thuoc dau vao mo hinh (de quy doi sau nho)")
    g.add_argument("--drop-fallback", action="store_true", help="bo cac mau ma SAM tach that bai")
    g.add_argument("--min-contrast", type=float, default=0.0, help="bo mau co do tuong phan LAB voi nen < nguong")
    g.add_argument("--skip-no-leaf", action="store_true", help="khong dung anh nen co it la (< --min-leaf)")
    g.add_argument("--min-leaf", type=float, default=0.15, help="ty le dien tich la toi thieu cua anh nen")
    g.add_argument("--tries", type=int, default=30)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--prefix", default="syn")
    g.add_argument("--n-preview", type=int, default=30)
    g.add_argument("--bank-cache", default=None, help="file luu kho mau de cac cau hinh sau khoi chay SAM lai")
    args = ap.parse_args()
    cmd_stats(args) if args.cmd == "stats" else cmd_gen(args)


if __name__ == "__main__":
    main()
