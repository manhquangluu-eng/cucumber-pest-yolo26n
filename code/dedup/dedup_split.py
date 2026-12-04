"""Algorithm 1: find duplicate / near-duplicate images and re-split a YOLO dataset by source-image group.

Two images are treated as copies of the same source image if EITHER
  (a) the cosine similarity of their YOLO11n-cls embeddings (average of the image and its
      horizontal flip) is >= --cos (default 0.985), OR
  (b) SIFT keypoints matched with Lowe's ratio test give an affine transform (RANSAC)
      supported by >= --inliers inlier matches (default 12).
Candidate pairs for (b) are the --topk nearest neighbours in embedding space, also
considering the three 90-degree rotations of each image.
Copies are merged into source-image groups with union-find, groups are shuffled and assigned
to train/valid/test (default 6:2:2 of the groups), and valid/test keep one image per group
(the rest are dropped). All copies stay in train.

Usage
-----
    python dedup_split.py --data path/to/yolo_dataset --out path/to/clean_split \
        [--extra path/to/other_dataset] [--ratio 0.6 0.2 0.2] [--seed 0]

`--data` must contain train/ valid/ test/ (any subset) with images/ and labels/ and a data.yaml.
`--extra` (optional) is another YOLO dataset; any group that contains one of its images is
removed from the output (used to drop Melon images that also appear in Pests in Cucumber).

Outputs: <out>/{train,valid,test}/{images,labels}, <out>/data.yaml,
<out>/split_by_source_group.csv and <out>/split_report.txt.

Requirements: ultralytics, opencv-python, numpy, torch, pyyaml.
Notes: in the paper, the Pests in Cucumber split also (i) preferred a non-rotated copy for
valid/test and (ii) moved groups without such a copy to train; see the README.
"""
import argparse, csv, glob, os, random, shutil
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np
import yaml

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def list_images(root):
    items = []
    for sp in ('train', 'valid', 'test'):
        d = os.path.join(root, sp, 'images')
        if os.path.isdir(d):
            items += [(sp, os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXT)]
    return items


def label_of(img_path):
    return os.path.splitext(img_path.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep))[0] + '.txt'


def sift_features(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = 512 / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k, d = cv2.SIFT_create(nfeatures=600).detectAndCompute(g, None)
    if d is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    return np.float32([x.pt for x in k]), d.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--extra', default=None)
    ap.add_argument('--ratio', type=float, nargs=3, default=[0.6, 0.2, 0.2])
    ap.add_argument('--cos', type=float, default=0.985)
    ap.add_argument('--inliers', type=int, default=12)
    ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default=0)
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    items = list_images(a.data)
    paths, osplit = [p for _, p in items], [s for s, _ in items]
    extra = [p for _, p in list_images(a.extra)] if a.extra else []
    allp = paths + extra
    N, NM = len(allp), len(paths)
    print(f'{NM} images in --data, {len(extra)} in --extra')

    # (a) embeddings: image + horizontal flip, plus 90-degree rotations for candidate search
    th = [cv2.resize(cv2.imread(p), (224, 224), interpolation=cv2.INTER_AREA) for p in allp]
    cls = YOLO('yolo11n-cls.pt')

    def emb(arrs):
        out = []
        for i in range(0, len(arrs), 128):
            e = cls.embed(arrs[i:i + 128], imgsz=224, verbose=False, device=a.device)
            out.append(torch.stack([x.flatten() for x in e]).float().cpu())
        return torch.cat(out)

    def emb_flip(arrs):
        return torch.nn.functional.normalize(emb(arrs) + emb([np.ascontiguousarray(x[:, ::-1]) for x in arrs]), dim=1)

    E0 = emb_flip(th)
    S0 = (E0 @ E0.T).numpy()
    Sc = S0.copy()
    for k in (1, 2, 3):
        Ek = emb_flip([np.ascontiguousarray(np.rot90(x, k)) for x in th])
        Sc = np.maximum(Sc, (E0 @ Ek.T).numpy())
    np.fill_diagonal(S0, -1); np.fill_diagonal(Sc, -1)
    del th

    # (b) SIFT + RANSAC affine on candidate pairs
    with Pool(4) as pool:
        SF = pool.map(sift_features, allp, chunksize=32)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def sift_match(i, j):
        (pi, di), (pj, dj) = SF[i], SF[j]
        if len(di) < a.inliers or len(dj) < a.inliers:
            return False
        good = [m for m, n in bf.knnMatch(di.astype(np.float32), dj.astype(np.float32), k=2) if m.distance < 0.75 * n.distance]
        if len(good) < a.inliers:
            return False
        M, inl = cv2.estimateAffine2D(np.float32([pi[m.queryIdx] for m in good]), np.float32([pj[m.trainIdx] for m in good]),
                                      method=cv2.RANSAC, ransacReprojThreshold=3.0)
        return M is not None and int(inl.sum()) >= a.inliers

    par = list(range(N))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    n_cos = n_sift = 0
    for i, j in zip(*np.where(np.triu(S0 >= a.cos, 1))):
        par[find(i)] = find(j); n_cos += 1
    top = np.argsort(-Sc, axis=1)[:, :a.topk]
    cand = {(min(i, j), max(i, j)) for i in range(N) for j in top[i] if Sc[i, j] >= 0.5 and S0[i, j] < a.cos}
    for i, j in sorted(cand):
        if find(i) != find(j) and sift_match(i, j):
            par[find(i)] = find(j); n_sift += 1
    grp = [find(i) for i in range(N)]
    print(f'edges: cosine {n_cos}, SIFT-RANSAC {n_sift} (from {len(cand)} candidate pairs)')

    # group-wise split
    G = defaultdict(list)
    for i in range(NM):
        G[grp[i]].append(i)
    bad = {grp[i] for i in range(NM, N)} & set(G)
    gids = sorted(g for g in G if g not in bad)
    random.Random(a.seed).shuffle(gids)
    r0, r1 = a.ratio[0], a.ratio[0] + a.ratio[1]
    gsplit = {g: ('train' if k < r0 * len(gids) else 'valid' if k < r1 * len(gids) else 'test') for k, g in enumerate(gids)}
    nsplit = [None] * NM
    for g, mem in G.items():
        if g in bad:
            for i in mem:
                nsplit[i] = 'removed_overlap_with_extra'
            continue
        sp = gsplit[g]
        for k, i in enumerate(sorted(mem, key=lambda i: paths[i])):
            nsplit[i] = sp if (sp == 'train' or k == 0) else 'removed_duplicate'

    shutil.rmtree(a.out, ignore_errors=True)
    for i, p in enumerate(paths):
        if nsplit[i] in ('train', 'valid', 'test'):
            for kind, src in (('images', p), ('labels', label_of(p))):
                d = os.path.join(a.out, nsplit[i], kind)
                os.makedirs(d, exist_ok=True)
                if os.path.exists(src):
                    shutil.copyfile(src, os.path.join(d, os.path.basename(src)))
    names = yaml.safe_load(open(os.path.join(a.data, 'data.yaml')))['names']
    yaml.safe_dump(dict(path=os.path.abspath(a.out), train='train/images', val='valid/images', test='test/images', names=names),
                   open(os.path.join(a.out, 'data.yaml'), 'w'), sort_keys=False)
    with open(os.path.join(a.out, 'split_by_source_group.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['file', 'original_split', 'source_group', 'new_split'])
        for i, p in enumerate(paths):
            w.writerow([os.path.basename(p), osplit[i], grp[i], nsplit[i]])

    rep = [f'images: {NM}, source-image groups: {len(G)}']
    for sp in ('test', 'valid'):
        ids = [i for i in range(NM) if osplit[i] == sp]
        k = sum(any(osplit[o] == 'train' for o in G[grp[i]] if o != i) for i in ids)
        rep.append(f'original split: {k}/{len(ids)} {sp} images have a copy in train')
    for sp in ('train', 'valid', 'test'):
        sel = [i for i in range(NM) if nsplit[i] == sp]
        rep.append(f'clean split [{sp}]: {len(sel)} images from {len({grp[i] for i in sel})} groups')
    rep.append('dropped: ' + str(dict(Counter(s for s in nsplit if s.startswith('removed')))))
    open(os.path.join(a.out, 'split_report.txt'), 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
