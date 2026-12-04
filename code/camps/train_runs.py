#!/usr/bin/env python3
"""
Train YOLO26n nhieu seed voi cung giao thuc, roi danh gia tren tap TEST va ghi vao results.csv.

Giao thuc cong bang "cung so vong lap": neu data.yaml nam canh camps_meta.json (tuc la co anh tong hop
voi ty le r), so epoch tu dong = round(epochs / (1 + r)), de tong so buoc cap nhat bang baseline.
Tat bang --no-equal-iters neu muon cung so epoch.

Vi du:
  python train_runs.py --data data.yaml             --name E0_base  --seeds 0 1 2
  python train_runs.py --data synth/camps/data.yaml --name E1_camps --seeds 0 1 2
  python train_runs.py --summary                     # in bang trung binh +- do lech chuan
  # Chung cat tri thuc (thay YOLO26l -> hoc sinh YOLO26n), cung giao thuc voi baseline:
  python train_runs.py --data data.yaml --name E9_teacherL --model yolo26l.pt --seeds 0
  python train_runs.py --data data.yaml --name E10_distill --distill-model runs/E9_teacherL_s0/weights/best.pt --seeds 0 1 2
"""
import argparse
import csv
import json
from pathlib import Path

FIELDS = ["name", "seed", "epochs", "data", "P", "R", "mAP50", "mAP50_95", "params_M", "GFLOPs", "weights"]


def summarize(csv_path):
    import numpy as np

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if not rows:
        print("Chua co ket qua.")
        return
    groups = {}
    for r in rows:
        groups.setdefault(r["name"], []).append(r)
    print(f"\n{'cau hinh':<22}{'n':>3}{'P':>15}{'R':>15}{'mAP50':>15}{'mAP50-95':>15}")
    for name, rs in groups.items():
        cells = []
        for k in ("P", "R", "mAP50", "mAP50_95"):
            v = np.array([float(r[k]) for r in rs]) * 100
            cells.append(f"{v.mean():6.2f}±{v.std(ddof=1) if len(v) > 1 else 0:4.2f}")
        print(f"{name:<22}{len(rs):>3}" + "".join(f"{c:>15}" for c in cells))
    print("(gia tri %, trung binh ± do lech chuan giua cac seed, danh gia tren tap TEST)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--name")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", default="runs_camps")
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--no-equal-iters", action="store_true")
    ap.add_argument("--distill-model", default=None, help="duong dan best.pt cua mo hinh thay (bat chung cat)")
    ap.add_argument("--dis", type=float, default=6.0)
    ap.add_argument("--dlog", type=float, default=1.0)
    ap.add_argument("--dgrad", type=float, default=0.5)
    ap.add_argument("--dlam", type=float, default=1.0)
    ap.add_argument("--summary", action="store_true", help="chi in bang tong hop tu results.csv")
    args = ap.parse_args()

    if args.summary:
        summarize(args.results)
        return
    if not args.data or not args.name:
        ap.error("can --data va --name")

    from ultralytics import YOLO

    epochs = args.epochs
    meta = Path(args.data).resolve().parent / "camps_meta.json"
    if meta.exists() and not args.no_equal_iters:
        r = json.loads(meta.read_text(encoding="utf-8"))["ratio"]
        epochs = max(1, round(args.epochs / (1 + r)))
        print(f"[cung so vong lap] ratio={r} -> epochs={epochs} (baseline {args.epochs})")

    kd = {}
    if args.distill_model:
        if not Path(args.distill_model).exists():
            raise SystemExit(f"Khong thay mo hinh thay: {args.distill_model}")
        kd = dict(distill_model=str(Path(args.distill_model).resolve()), dis=args.dis, dlog=args.dlog,
                  dgrad=args.dgrad, dlam=args.dlam)
        print(f"[chung cat] thay = {kd['distill_model']}")

    new_file = not Path(args.results).exists()
    for seed in args.seeds:
        run = f"{args.name}_s{seed}"
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=seed,
            deterministic=True,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=run,
            exist_ok=True,
            plots=True,
            **kd,
        )
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        m = YOLO(str(best))
        met = m.val(data=args.data, split="test", imgsz=args.imgsz, batch=args.batch, device=args.device,
                    project=args.project, name=f"{run}_test", exist_ok=True)
        try:
            from ultralytics.utils.torch_utils import get_flops, get_num_params

            params, flops = get_num_params(m.model) / 1e6, get_flops(m.model, args.imgsz)
        except Exception:
            params, flops = float("nan"), float("nan")
        row = dict(name=args.name, seed=seed, epochs=epochs, data=args.data, P=met.box.mp, R=met.box.mr,
                   mAP50=met.box.map50, mAP50_95=met.box.map, params_M=round(params, 3), GFLOPs=round(flops, 2),
                   weights=str(best))
        with open(args.results, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
                new_file = False
            w.writerow(row)
        print(f"==> {run}: mAP50={met.box.map50:.4f}  mAP50-95={met.box.map:.4f}")
    summarize(args.results)


if __name__ == "__main__":  # bat buoc tren Windows
    main()
