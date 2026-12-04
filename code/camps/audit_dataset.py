#!/usr/bin/env python3
"""
Kiem tra (audit) dataset YOLO truoc khi lam bai bao:
  1. So anh, so doi tuong moi lop, anh khong nhan
  2. Kich thuoc doi tuong (nho/vua/lon theo COCO o imgsz), ty le hop chiem >50% anh
  3. Dau hieu anh da bi TANG CUONG (xoay -> goc den) trong tung tap, nhat la val/test
  4. Anh TRUNG / GAN TRUNG giua cac tap (ro ri du lieu) bang embedding CNN + cosine
     -> luu anh doi chieu de xem bang mat

Vi du (chay tai thu muc chua train/ valid/ testMoi/):
  python audit_dataset.py --root "D:/.../clean/final" --splits train valid testMoi --names Aphids Fruitfly Pumpkin-Beetle Serpentine-leafminer Whitefly Leaf-mine
Ket qua: audit_report.txt, audit_pairs_*.jpg trong thu muc --out
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, im):
    cv2.imencode(".jpg", im)[1].tofile(str(p))


def black_corner(im):
    """True neu >=2 goc anh la vung nen dong nhat, toi (den/xam toi) - dau hieu xoay/shear cua Roboflow."""
    h, w = im.shape[:2]
    k = max(8, min(h, w) // 20)
    corners = [im[:k, :k], im[:k, -k:], im[-k:, :k], im[-k:, -k:]]
    n = sum((c.std() < 3) and (c.mean() < 55) for c in corners)
    return n >= 2


def dhash(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return np.packbits(bits).view(">u8")[0]


def hamming_pairs(H, maxd):
    """Tra ve cac cap (i, j, d) co khoang cach Hamming <= maxd."""
    H = H.astype(np.uint64)
    out = []
    for i in range(len(H) - 1):
        x = np.bitwise_xor(H[i + 1 :], H[i])
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for k in np.flatnonzero(d <= maxd):
            out.append((i, i + 1 + int(k), int(d[k])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--sim", type=float, default=0.97, help="nguong cosine de nghi ngo gan trung (can xem bang mat)")
    ap.add_argument("--hash-dist", type=int, default=4, help="Hamming dHash <= nguong nay = trung gan nhu y het")
    ap.add_argument("--embed-model", default="yolo11n-cls.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="audit_out")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = []

    def log(s=""):
        print(s)
        rep.append(s)

    files, split_of, hashes = [], [], []
    for sp in args.splits:
        imgs = sorted(p for p in (root / sp / "images").rglob("*") if p.suffix.lower() in IMG_EXT)
        files += imgs
        split_of += [sp] * len(imgs)
        cnt, buckets, big, empty, aug, per_img, shapes = Counter(), Counter(), 0, 0, 0, [], Counter()
        n_obj = 0
        for p in imgs:
            im = imread(p)
            h, w = im.shape[:2]
            shapes[f"{w}x{h}"] += 1
            hashes.append(dhash(im))
            aug += black_corner(im)
            lp = root / sp / "labels" / (p.stem + ".txt")
            rows = [l.split() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()] if lp.exists() else []
            if not rows:
                empty += 1
            per_img.append(len(rows))
            s = args.imgsz / max(w, h)
            for r in rows:
                c = int(float(r[0]))
                bw, bh = float(r[3]), float(r[4])
                cnt[c] += 1
                n_obj += 1
                a = bw * w * s * bh * h * s
                buckets["nho" if a < 32**2 else "vua" if a < 96**2 else "lon"] += 1
                big += bw * bh > 0.5
        log(f"\n===== [{sp}] {len(imgs)} anh, {n_obj} doi tuong, {empty} anh khong nhan")
        log(f"  kich thuoc anh pho bien: {shapes.most_common(3)}")
        log(f"  anh co dau hieu da tang cuong (goc den do xoay): {aug} ({aug / max(1, len(imgs)):.0%})")
        log(f"  doi tuong/anh: TB {np.mean(per_img):.2f}, max {max(per_img) if per_img else 0}")
        tot = max(1, n_obj)
        log(f"  nho/vua/lon (COCO @ {args.imgsz}): {buckets['nho']} ({buckets['nho'] / tot:.0%}) / "
            f"{buckets['vua']} ({buckets['vua'] / tot:.0%}) / {buckets['lon']} ({buckets['lon'] / tot:.0%})")
        log(f"  hop chiem >50% dien tich anh: {big} ({big / tot:.0%})")
        for i, n in enumerate(args.names):
            log(f"    {n:<24}{cnt[i]:>6}")

    # ---- (a) trung gan nhu y het: dHash (ca ban lat ngang)
    sp_arr = np.array(split_of)
    log(f"\n===== Anh TRUNG gan nhu y het (dHash Hamming <= {args.hash_dist}) - do tin cay cao")
    hp = hamming_pairs(np.array(hashes), args.hash_dist)
    agg = Counter(tuple(sorted((sp_arr[i], sp_arr[j]))) for i, j, _ in hp)
    for k, v in sorted(agg.items()):
        log(f"  {k[0]} <-> {k[1]}: {v} cap")
    if not hp:
        log("  khong co")
    with open(out / "audit_exact_dups.txt", "w", encoding="utf-8") as f:
        for i, j, d in hp:
            f.write(f"{d}\t{files[i]}\t{files[j]}\n")

    # ---- (b) gan trung theo noi dung (vd ban xoay/cat cua cung mot anh) bang embedding
    log(f"\n===== NGHI NGO gan trung theo noi dung (cosine >= {args.sim}, {args.embed_model}) - CAN XEM ANH DOI CHIEU")
    from ultralytics import YOLO

    m = YOLO(args.embed_model)
    embs = []
    B = 64
    for i in range(0, len(files), B):
        batch = [imread(p) for p in files[i : i + B]]
        e = m.embed(batch, imgsz=224, device=args.device, verbose=False)
        embs += [x.cpu().numpy().ravel() for x in e]
    E = np.stack(embs).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    S = E @ E.T
    np.fill_diagonal(S, -1)
    pairs = {}
    ii, jj = np.where(np.triu(S, 1) >= args.sim)
    for i, j in zip(ii, jj):
        key = tuple(sorted((sp_arr[i], sp_arr[j])))
        pairs.setdefault(key, []).append((float(S[i, j]), i, j))
    for key in sorted(pairs):
        lst = sorted(pairs[key], reverse=True)
        a, b = key
        if a == b:
            log(f"  trong tap {a}: {len(lst)} cap gan trung")
        else:
            imgs_b = {j if sp_arr[j] == b else i for _, i, j in lst}
            log(f"  GIUA {a} <-> {b}: {len(lst)} cap; {len(imgs_b)} anh cua '{b}' co ban gan trung ben '{a}'")
        tiles = []
        for s, i, j in lst[:24]:
            t1 = cv2.resize(imread(files[i]), (200, 200))
            t2 = cv2.resize(imread(files[j]), (200, 200))
            t = np.hstack([t1, t2])
            cv2.putText(t, f"{sp_arr[i]}|{sp_arr[j]} {s:.3f}", (3, 195), 0, 0.45, (0, 255, 255), 1)
            tiles.append(t)
        if tiles:
            while len(tiles) % 3:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[k : k + 3]) for k in range(0, len(tiles), 3)])
            imwrite(out / f"audit_pairs_{a}_{b}.jpg", sheet)
        with open(out / f"audit_pairs_{a}_{b}.txt", "w", encoding="utf-8") as f:
            for s, i, j in lst:
                f.write(f"{s:.4f}\t{files[i]}\t{files[j]}\n")
    if not pairs:
        log("  khong tim thay cap nao")
    (out / "audit_report.txt").write_text("\n".join(rep), encoding="utf-8")
    print(f"\nDa luu bao cao va anh doi chieu vao: {out.resolve()}")


if __name__ == "__main__":
    main()
