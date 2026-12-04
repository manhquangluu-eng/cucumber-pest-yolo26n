# Clean data splits, CAMPS and knowledge distillation for YOLO26n cucumber pest detection

Code, clean data splits, audited labels and per-run results for the paper

> **Nghiên cứu thuật toán xây dựng bộ dữ liệu sạch và chưng cất tri thức cho mô hình YOLO26n phát hiện sâu hại trên lá dưa chuột nhằm ứng dụng trên thiết bị biên hỗ trợ nông nghiệp thông minh**
> (A clean-dataset algorithm and knowledge distillation for YOLO26n detection of pests on cucumber leaves for edge devices in smart agriculture), submitted to *VNU Journal of Science: Computer Science and Communication Engineering*.

The repository does **not** contain images. It contains everything needed to rebuild the exact
train/valid/test splits from the public Roboflow exports, the audited labels, the training and
evaluation code, and the raw numbers behind every table in the paper.

## Summary of findings

| Dataset | Finding |
|---|---|
| Pests in Cucumber (4,182 images, 5 classes) | 418/437 original test images (95.7%) have a copy in the training set. The same YOLO26n scores 51.46 ± 0.53 mAP@0.5:0.95 on the original split and 42.03 ± 0.86 on the clean split (+9.4 points of inflation). |
| Pests in Cucumber, clean split | CAMPS (+1.21 pp), feature-based distillation from YOLO26l (+1.15 pp) and their combination (+1.12 pp) improve YOLO26n mAP@0.5:0.95 by similar amounts (p ≈ 0.22–0.23, 3 seeds), with no change in parameters or inference time. |
| Pests in Cucumber, label audit | 48/112 clean test images (43%) have inconsistent labels, mostly Aphids and Whitefly. |
| Melon Cantaloupe Pest (4,758 images, 4 classes) | CAMPS + distillation: 43.34 ± 1.22 vs. 41.94 ± 2.05 mAP@0.5:0.95 for the baseline (+1.40 pp, p = 0.38, 3 seeds). |
| Android (TFLite FP32, 416×416, CPU) | ≈ 36 ms/image for every model; no model differs significantly from the baseline (bootstrap 95% CI). |

## Repository layout

```
data/
  pests_in_cucumber/
    split_by_source_group.csv   every image of the Roboflow export -> source-image group -> new split
    labels.zip                  audited YOLO labels of the clean split (2,644 / 110 / 112 images);
                                unzip to obtain labels/{train,valid,test}/
    label_audit_test.csv        the 48 clean-test images with inconsistent labels and the issue type
    split_report.txt            statistics of the original and clean splits
    data.yaml
  melon_cantaloupe_pest/
    split_by_source_group.csv   same format, for the raw (non-augmented) Melon export
    split_report.txt
    data.yaml
code/
  dedup/dedup_split.py          Algorithm 1: duplicate detection (SIFT-RANSAC + embedding cosine),
                                union-find grouping and group-wise split
  dedup/rebuild_split.py        rebuild the clean splits from a Roboflow export and the CSV above
  camps/camps.py                CAMPS data synthesis (MobileSAM masks, ExG + Otsu leaf mask,
                                class-size sampling, LAB harmonisation, class balancing)
  camps/train_runs.py           multi-seed training/evaluation with equal numbers of updates
  camps/eval_coco.py, eval_all.py, audit_dataset.py
  evaluation/tflite_benchmark.py TFLite benchmark (speed, P/R/F1, mAP, paired bootstrap CI)
  evaluation/subsets_and_hard_cases.py, resolution_sweep.py   Tables 9-10 and Section 6.4
notebooks/                      Kaggle notebooks used for the experiments
android_eval/                   evaluation code of the Android benchmark app (Java)
results/                        per-run metrics (one row per configuration and seed)
```

## Datasets

| Dataset | Source | License |
|---|---|---|
| Pests in Cucumber, version 4 (AIMIT) | https://universe.roboflow.com/aimit-hzrwu/pests-in-cucumber-ht6dx/dataset/4 | CC BY 4.0 |
| Melon Cantaloupe Pest (proyectos2024) | https://universe.roboflow.com/proyectos2024-bfba8/melon-cantaloupe-pest-crdsb | CC BY 4.0 |

* **Pests in Cucumber.** The export (512×512, 4,196 images) was used after removing 14 images and
  correcting labels (4,182 images). The labels in `data/pests_in_cucumber/labels` are the corrected
  labels of the clean split.
* **Melon Cantaloupe Pest.** The project was forked and exported with **no preprocessing and no
  augmentation** (4,758 images). Images were resized to a longest side of 1,024 px before training and
  143 polygon labels were converted to boxes (`rebuild_split.py` does the conversion).

Some images in these community datasets come from stock-photo websites and carry watermarks, which is
why images are not redistributed here. Please cite the original datasets when you use them.

## Reproducing the clean splits

```bash
pip install -r requirements.txt
# 1) download each dataset from Roboflow in YOLO format (versions above)
# 2) rebuild the clean split
python code/dedup/rebuild_split.py --export <pests_in_cucumber_export> \
    --csv data/pests_in_cucumber/split_by_source_group.csv \
    --labels data/pests_in_cucumber/labels --yaml data/pests_in_cucumber/data.yaml \
    --out datasets/pests_in_cucumber_clean
python code/dedup/rebuild_split.py --export <melon_export> \
    --csv data/melon_cantaloupe_pest/split_by_source_group.csv \
    --yaml data/melon_cantaloupe_pest/data.yaml --out datasets/melon_clean
```

To run Algorithm 1 on a new dataset:

```bash
python code/dedup/dedup_split.py --data <yolo_dataset> --out <clean_split> --ratio 0.6 0.2 0.2 --seed 0
```

Notes on the splits in the paper:

* **Pests in Cucumber.** Groups were split 6:2:2; in valid and test one **non-rotated** copy per group
  was kept (column `background_corners` ≥ 2 marks rotated/tilted copies), groups without such a copy
  were moved to train, and 1,316 copies were removed. Final split: 2,644 / 110 / 112 images from
  496 / 105 / 104 groups, with no group shared between sets.
* **Melon Cantaloupe Pest.** The split was produced by `dedup_split.py` without the optional
  cross-check against Pests in Cucumber (`--extra`). Chains of consecutive photos of the same scene were merged into very large
  groups (largest: 979 images), which makes the clean test set small (152 images). The duplicate
  rate of the original Melon split is therefore **not** reported in the paper; a stricter merge rule
  is left for future work.

## Training protocol

Ultralytics 8.4.192, COCO-pretrained `yolo26n.pt`, 640×640, batch 16, 100 epochs, deterministic,
seeds 0–2 (0–4 for the baseline on the clean Pests in Cucumber split). Runs with synthetic images use
`epochs / (1 + r)` epochs so that every configuration gets the same number of optimizer updates.
CAMPS: α = 0.5, k_max = 3, r = 1. Distillation: teacher YOLO26l (seed 0), MLP projector,
score-weighted L2 feature loss, λ_dis = 6.0. Model selection uses validation mAP@0.5:0.95; the test set
is evaluated once. Differences are tested with Welch's t-test.

## Results files

Every number in the paper's tables can be traced to a file below.

| Paper | File |
|---|---|
| Table 1 | `data/pests_in_cucumber/split_report.txt`, `split_by_source_group.csv` |
| Table 2 | `results/pests_in_cucumber_dataset_statistics.csv` (boxes per class, median box size, share < 16 px) |
| Tables 3, 4, 5 | `results/pests_in_cucumber_per_run.csv` (P, R, mAP@0.5, mAP@0.5:0.95, parameters, GFLOPs of every run) |
| Table 4, valid column | `results/training_curves/pests_in_cucumber/*.csv` (best validation mAP@0.5:0.95 of each run) |
| Table 6 | `results/melon_per_run.csv`, `results/melon_summary.csv`, `results/melon_metrics/*.json` (incl. per-class AP) |
| Table 7 | `results/pests_in_cucumber_per_class_coco.csv` (COCO AP, AP50, AP75, AP by size, AP per class) |
| Table 8, Section 6.2 | `data/pests_in_cucumber/label_audit_test.csv` |
| Table 9; Table 10 (full test set); Table 11 (accuracy) | `results/pests_in_cucumber_tflite_eval_pc/`: PC re-run of the Android evaluation with the same TFLite models (416×416), within 0.3 points of the app; metrics with bootstrap CI, AP per class, all predictions at conf ≥ 0.25 |
| Section 5.3, Android | `results/melon_android_report_vi.txt` |
| Table 10 (all three subsets) | `results/pests_in_cucumber_tflite_eval_pc/table10_test_subsets.csv` |
| Table 9 | `results/pests_in_cucumber_tflite_eval_pc/per_image_missed_conf_0.25.csv`, `table9_boxes_missed_by_all_models.csv` |
| Section 6.4 | `results/pests_in_cucumber_resolution_sweep.csv` (seed 0 is the value reported in the paper) |

Training curves (Ultralytics `results.csv`) of all runs are in `results/training_curves/`.

Configuration names (Pests in Cucumber):

| Name | Configuration |
|---|---|
| `E8_leaky` | YOLO26n on the original Roboflow split (duplicates across sets) |
| `E0_base` | YOLO26n baseline on the clean split |
| `E1_cp` | + Copy-Paste (random position and scale) |
| `E2_leaf` | + paste on leaf regions only |
| `E3_scale` | + class-specific instance sizes |
| `E4_harm` | + LAB colour harmonisation and feathering |
| `E5_camps` | + class balancing = full CAMPS |
| `E9_teacherL` | YOLO26l teacher |
| `E10_distill` | YOLO26n + feature distillation |
| `E11_campsKD` | YOLO26n + CAMPS + distillation |

Trained weights (`.pt`, `.tflite`) are available under **Releases**.

## Citation

If you use this repository, please cite the paper (citation to be added after publication) and the
two Roboflow datasets listed above.

## License

Code: MIT. Split lists and labels: CC BY 4.0, derived from the original Roboflow datasets.
