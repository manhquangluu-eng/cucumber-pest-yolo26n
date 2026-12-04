"""Rebuild the clean (group-wise) splits used in the paper from the original Roboflow exports.

Images are not redistributed in this repository. Download the Roboflow export in YOLO format
(see the README for the exact dataset versions), then run, for example:

    # Pests in Cucumber (uses the audited labels shipped in data/pests_in_cucumber/labels)
    python code/dedup/rebuild_split.py --export path/to/pests_in_cucumber_export \
        --csv data/pests_in_cucumber/split_by_source_group.csv \
        --labels data/pests_in_cucumber/labels --yaml data/pests_in_cucumber/data.yaml \
        --out datasets/pests_in_cucumber_clean

    # Melon Cantaloupe Pest (raw export, no preprocessing or augmentation; labels from the export,
    # polygon labels are converted to bounding boxes)
    python code/dedup/rebuild_split.py --export path/to/melon_export \
        --csv data/melon_cantaloupe_pest/split_by_source_group.csv \
        --yaml data/melon_cantaloupe_pest/data.yaml --out datasets/melon_clean

Rows whose new_split is train/valid/test are copied; removed duplicates are skipped.
Files are matched by name; Roboflow keeps the ".rf.<hash>" suffix stable within one dataset
version, so use the version given in the README.
"""
import argparse, csv, os, shutil
import numpy as np


def to_boxes(text):
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) == 5:
            out.append(' '.join(p))
        elif len(p) > 5:  # polygon -> bounding box
            xy = np.array(p[1:], float).reshape(-1, 2).clip(0, 1)
            (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
            out.append(f'{p[0]} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}')
    return '\n'.join(out) + ('\n' if out else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--export', required=True, help='Roboflow YOLO export folder (contains train/ valid/ test/)')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--labels', default=None, help='folder with <split>/<stem>.txt labels to use instead of the export labels')
    ap.add_argument('--yaml', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    index = {}
    for sp in ('train', 'valid', 'test'):
        d = os.path.join(a.export, sp, 'images')
        if os.path.isdir(d):
            for f in os.listdir(d):
                index[os.path.splitext(f)[0]] = os.path.join(d, f)

    n_ok, missing = 0, []
    for row in csv.DictReader(open(a.csv, newline='')):
        sp = row['new_split']
        if sp not in ('train', 'valid', 'test'):
            continue
        name = row.get('original_path') or row.get('file')
        stem = os.path.splitext(os.path.basename(name))[0]
        src = index.get(stem)
        if src is None:
            missing.append(stem)
            continue
        for kind in ('images', 'labels'):
            os.makedirs(os.path.join(a.out, sp, kind), exist_ok=True)
        shutil.copyfile(src, os.path.join(a.out, sp, 'images', os.path.basename(src)))
        if a.labels:
            lab = open(os.path.join(a.labels, sp, stem + '.txt')).read()
        else:
            lp = os.path.splitext(src.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep))[0] + '.txt'
            lab = open(lp).read() if os.path.exists(lp) else ''
        open(os.path.join(a.out, sp, 'labels', stem + '.txt'), 'w').write(to_boxes(lab))
        n_ok += 1

    y = open(a.yaml).read()
    open(os.path.join(a.out, 'data.yaml'), 'w').write(f'path: {os.path.abspath(a.out)}\n' + y)
    print(f'copied {n_ok} images to {a.out}')
    if missing:
        print(f'WARNING: {len(missing)} images listed in the CSV were not found in the export, e.g. {missing[:3]}')


if __name__ == '__main__':
    main()
