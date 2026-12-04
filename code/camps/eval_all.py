#!/usr/bin/env python3
"""
Cham diem CHI TIET tat ca mo hinh tim thay (best.pt) tren tap TEST:
AP, AP50, AP_small/medium/large va AP tung lop (chuan COCO, dung du doan cua Ultralytics).

Ten cau hinh va seed lay tu duong dan, vd ...\\E5_camps_s1\\weights\\best.pt -> (E5_camps, 1)
hoac ten file weights_e0\\E0_base_s0.pt -> (E0_base, 0).

Vi du:
  python camps\\eval_all.py --data dataset_v3\\data.yaml --roots runs kaggle_out weights_e0 --out results_chitiet.csv
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camps import list_images, split_entries  # noqa: E402
from eval_coco import build_gt, evaluate  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402

PAT = re.compile(r"(E\d+_[A-Za-z0-9]+)_s(\d+)")
KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]


def find_weights(roots):
    found = {}
    for r in roots:
        r = Path(r)
        if not r.exists():
            print(f"(bo qua, khong thay thu muc: {r})")
            continue
        for p in sorted(r.rglob("*.pt")):
            if p.name not in ("best.pt",) and not PAT.search(p.stem):
                continue
            if "_test" in p.parent.name:
                continue
            ms = PAT.findall(str(p))
            if not ms:
                continue
            name, seed = ms[-1]
            found.setdefault((name, int(seed)), p)  # lay ban dau tien neu trung
    return found


def summarize(rows, names):
    groups = defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r)
    cols = KEYS + [f"AP_{n}" for n in names]
    print("\n" + "cau hinh".ljust(12) + "n".rjust(3) + "".join(c[:14].rjust(15) for c in cols))
    for name in sorted(groups):
        rs = groups[name]
        cells = []
        for c in cols:
            v = np.array([float(r[c]) for r in rs]) * 100
            v = v[v >= 0]
            cells.append(f"{v.mean():6.2f}±{v.std(ddof=1) if len(v) > 1 else 0:4.2f}" if len(v) else "-")
        print(name.ljust(12) + str(len(rs)).rjust(3) + "".join(x.rjust(15) for x in cells))
    print("(%, trung binh ± do lech chuan giua cac seed; AP = mAP@0.5:0.95; nho/vua/lon tinh o kich thuoc anh dau vao)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default=None)
    ap.add_argument("--size-ref", choices=["model", "original"], default="model")
    ap.add_argument("--out", default="results_chitiet.csv")
    ap.add_argument("--summary", action="store_true", help="chi in bang tu file --out")
    args = ap.parse_args()

    data = check_det_dataset(args.data)
    names = list(data["names"].values()) if isinstance(data["names"], dict) else list(data["names"])
    if args.summary:
        summarize(list(csv.DictReader(open(args.out, encoding="utf-8"))), names)
        return
    imgs = list_images(data[args.split])
    if not split_entries(data.get(args.split)):
        raise SystemExit(f"data.yaml khong co tap '{args.split}'")
    gt, scales = build_gt(imgs, names, args.imgsz, args.size_ref)
    W = find_weights(args.roots)
    print(f"Tim thay {len(W)} mo hinh: " + ", ".join(f"{n}_s{s}" for n, s in sorted(W)))
    done = set()
    if Path(args.out).exists():
        done = {(r["name"], int(r["seed"])) for r in csv.DictReader(open(args.out, encoding="utf-8"))}
    fields = ["name", "seed", "weights"] + KEYS + [f"AP_{n}" for n in names]
    new = not Path(args.out).exists()
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for (name, seed), p in sorted(W.items()):
            if (name, seed) in done:
                continue
            stats, per_cls, _ = evaluate(str(p), imgs, gt, scales, names, args)
            row = dict(name=name, seed=seed, weights=str(p), **{k: f"{v:.4f}" for k, v in zip(KEYS, stats)},
                       **{f"AP_{n}": f"{per_cls[n]:.4f}" for n in names})
            w.writerow(row)
            f.flush()
            print(f"  xong {name}_s{seed}: AP={stats[0] * 100:.2f} AP_small={stats[3] * 100:.2f}")
    summarize(list(csv.DictReader(open(args.out, encoding="utf-8"))), names)


if __name__ == "__main__":
    main()
