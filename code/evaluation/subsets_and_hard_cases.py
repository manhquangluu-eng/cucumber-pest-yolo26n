"""Table 9 and Table 10 of the paper: TFLite models (416x416) on the clean test set.
Usage: python code/evaluation/subsets_and_hard_cases.py  (edit the paths below)
Needs tflite_benchmark.py in the same folder, ai-edge-litert, opencv-python, pillow, numpy.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = 'datasets/pests_in_cucumber_clean/test'          # images/ + labels/
AUDIT = os.path.join(HERE, '..', '..', 'data', 'pests_in_cucumber', 'label_audit_test.csv')
MODELS = [('Goc', 'release/cucumber_yolo26n_baseline.tflite'), ('CAMPS', 'release/cucumber_yolo26n_camps.tflite'),
          ('ChungCat', 'release/cucumber_yolo26n_kd.tflite'), ('CAMPS+CC', 'release/cucumber_yolo26n_camps_kd.tflite')]
LABELS = os.path.join(HERE, 'labels.txt')
import json,csv,numpy as np
sys.path.insert(0,HERE); import tflite_benchmark as K
models=MODELS
dets=[K.Detector(K.ModelInfo(n,n,n,p,LABELS),2) for n,p in models]
items=K.list_dataset(TEST_DIR)
samples=[]
for ip,lp in items:
    img=K.load_image(ip); gt=K.parse_yolo_labels(open(lp,encoding='utf-8').read())
    s=dict(name=os.path.basename(ip),gt=gt,dets=[d.detect(img,K.MIN_CONF,K.EVAL_NMS_IOU)[0] for d in dets]); samples.append(s)
nc=5
bad={r['image_stem'] for r in csv.DictReader(open(AUDIT))}
stem=lambda n: os.path.splitext(n)[0]
A=max(samples,key=lambda s:len(s['gt']))
subs={'full':samples,'without_image_A':[s for s in samples if s is not A],'clear_labels_only':[s for s in samples if stem(s['name']) not in bad]}
rows=[]
for k,S in subs.items():
    nb=sum(len(s['gt']) for s in S)
    r=dict(subset=k,images=len(S),boxes=nb)
    for m,(n,_) in enumerate(models):
        r[f'{n}_mAP50_95']=round(100*K.map5095(S,m,nc),1); r[f'{n}_mAP50']=round(100*K.nanmean(K.ap_per_class(S,m,nc,K.THRS[0])),1)
        p=K.prf(S,m,0.25,0.5); r[f'{n}_R']=round(100*p['R'],1)
    rows.append(r); print(r,flush=True)
print('image A:',A['name'],len(A['gt']))
with open('table10_subsets.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Table 9: missed per image at conf 0.25 by all models
out=[]
for s in samples:
    miss=[]
    for m in range(len(models)):
        d=K.sorted_desc(K.filt(s['dets'][m],0.25)); tp=K.greedy_match(d,s['gt'],0.5); miss.append(len(s['gt'])-sum(tp))
    out.append((s['name'],len(s['gt']),*miss))
with open('per_image_missed_conf025.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['image','gt_boxes']+[f'missed_{n}' for n,_ in models]);w.writerows(out)
for o in sorted(out,key=lambda o:-min(o[2:]))[:7]: print(o)

def matched_gt(d,gt,thr=0.5):
    used=[False]*len(gt)
    for x in K.sorted_desc(d):
        best,bi=-1,thr
        for j,g in enumerate(gt):
            if used[j] or g[5]!=x[5]: continue
            v=K.iou_one(x,g)
            if v>=bi: bi,best=v,j
        if best>=0: used[best]=True
    return used
rows=[]
for s in samples:
    hit=[matched_gt(K.filt(s['dets'][m],0.25),s['gt']) for m in range(len(models))]
    missed_all=sum(not any(h[j] for h in hit) for j in range(len(s['gt'])))
    cls=sorted(set(['Aphids','Fruitfly','Pumpkin-Beetle','Serpentine-leafminer','Whitefly'][g[5]] for g in s['gt']))
    rows.append((s['name'],len(s['gt']),'/'.join(cls),missed_all))
rows.sort(key=lambda r:-r[3])
with open('table9_missed_by_all_models.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['image','gt_boxes','classes','boxes_missed_by_all_4_models_conf_0.25']);w.writerows(rows)
for r in rows[:8]: print(r)
