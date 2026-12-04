#!/usr/bin/env python3
"""
Danh gia chuan COCO tren tap TEST: AP, AP50, AP75, AP_small/medium/large va AP tung lop.

Mac dinh kich thuoc nho/vua/lon duoc tinh o do phan giai dau vao mo hinh (--size-ref model):
anh duoc quy ve canh dai = imgsz, nen "sau nho" la nho theo cach mo hinh thuc su nhin thay.

Vi du:
  python eval_coco.py --data data.yaml --weights runs_camps/E0_base_s0/weights/best.pt runs_camps/E1_camps_s0/weights/best.pt
"""
import argparse
import contextlib
import csv
import io
from pathlib import Path

from PIL import Image

from camps import list_images, read_labels, split_entries
from ultralytics.data.utils import check_det_dataset, exif_size


def build_gt(imgs, names, imgsz, size_ref):
    images, anns, scales = [], [], []
    aid = 1
    for i, p in enumerate(imgs):
        w, h = exif_size(Image.open(p))
        s = imgsz / max(w, h) if size_ref == "model" else 1.0
        scales.append(s)
        images.append(dict(id=i, file_name=str(p), width=w * s, height=h * s))
        for c, cx, cy, bw, bh in read_labels(p):
            x, y, ww, hh = (cx - bw / 2) * w * s, (cy - bh / 2) * h * s, bw * w * s, bh * h * s
            anns.append(dict(id=aid, image_id=i, category_id=int(c) + 1, bbox=[x, y, ww, hh], area=ww * hh, iscrowd=0))
            aid += 1
    cats = [dict(id=i + 1, name=n) for i, n in enumerate(names)]
    return dict(images=images, annotations=anns, categories=cats), scales


def evaluate(weights, imgs, gt, scales, names, args):
    """Dung CHINH du doan cua Ultralytics val (save_json) roi tinh COCOeval -> AP khop voi mAP cua Ultralytics."""
    import json
    import tempfile

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO

    idmap = {}
    for i, p in enumerate(imgs):
        st = Path(p).stem
        if st in idmap:
            raise SystemExit(f"Trung ten file '{st}' trong tap {args.split} - can doi ten de danh gia.")
        idmap[st] = i
        if st.isnumeric():
            idmap[str(int(st))] = i
    tmp = tempfile.mkdtemp(prefix="eval_coco_")
    model = YOLO(weights)
    r = model.val(data=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch, conf=args.conf,
                  device=args.device, save_json=True, plots=False, verbose=False, project=tmp, name="v", exist_ok=True)
    pj = json.loads((Path(r.save_dir) / "predictions.json").read_text())
    offset = 1 if pj and min(d["category_id"] for d in pj) == 0 else 0  # Ultralytics: id lop 1-based (tuy phien ban)
    dets = []
    for d in pj:
        i = idmap.get(str(d["image_id"]))
        if i is None:
            continue
        s = scales[i]
        x, y, w, h = d["bbox"]
        dets.append(dict(image_id=i, category_id=int(d["category_id"]) + offset, bbox=[x * s, y * s, w * s, h * s], score=d["score"]))
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
        cd = cg.loadRes(dets) if dets else None
    if cd is None:
        return [0.0] * 6, {n: 0.0 for n in names}, r
    E = COCOeval(cg, cd, "bbox")
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate()
        E.accumulate()
        E.summarize()
    stats = [float(x) for x in E.stats[:6]]
    prec = E.eval["precision"]  # [T, R, K, A, M]
    per_cls = {}
    for k, n in enumerate(names):
        pk = prec[:, :, k, 0, -1]
        pk = pk[pk > -1]
        per_cls[n] = float(pk.mean()) if pk.size else float("nan")
    return stats, per_cls, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml GOC (lay tap test)")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--size-ref", choices=["model", "original"], default="model")
    ap.add_argument("--out", default="results_coco.csv")
    args = ap.parse_args()

    data = check_det_dataset(args.data)
    names = list(data["names"].values()) if isinstance(data["names"], dict) else list(data["names"])
    if not split_entries(data.get(args.split)):
        raise SystemExit(f"data.yaml khong co tap '{args.split}'")
    imgs = list_images(data[args.split])
    gt, scales = build_gt(imgs, names, args.imgsz, args.size_ref)
    print(f"Tap {args.split}: {len(imgs)} anh, {len(gt['annotations'])} doi tuong")

    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    new_file = not Path(args.out).exists()
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["weights"] + keys + [f"AP_{n}" for n in names])
        for wt in args.weights:
            stats, per_cls, r = evaluate(wt, imgs, gt, scales, names, args)
            w.writerow([wt] + [f"{x:.4f}" for x in stats] + [f"{per_cls[n]:.4f}" for n in names])
            print(f"\n{wt}")
            print("  " + "  ".join(f"{k}={v * 100:.2f}" for k, v in zip(keys, stats)))
            print(f"  (doi chieu Ultralytics: mAP50={r.box.map50 * 100:.2f}  mAP50-95={r.box.map * 100:.2f})")
            print("  theo lop: " + ", ".join(f"{n}={v * 100:.1f}" for n, v in per_cls.items()))
    print(f"\nDa ghi: {args.out}  (-1 = khong co doi tuong o nhom kich thuoc do)")


if __name__ == "__main__":
    main()
