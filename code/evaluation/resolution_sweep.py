"""Section 6.4: baseline YOLO26n (seed 0-2) evaluated on the clean test set at 416/512/640/832 px.
Usage: python code/evaluation/resolution_sweep.py  (edit WEIGHTS and DATA)."""
WEIGHTS = "weights/E0_base_s{}.pt"
DATA = "datasets/pests_in_cucumber_clean/data.yaml"
import csv
from ultralytics import YOLO
rows=[]
for s in [0,1,2]:
    m=YOLO(WEIGHTS.format(s))
    for sz in [416,512,640,832]:
        r=m.val(data=DATA,split='test',imgsz=sz,batch=16,device='cpu',plots=False,verbose=False)
        names=m.names; ap={names[int(c)]:float(r.box.ap[i]) for i,c in enumerate(r.box.ap_class_index)}
        row=dict(model=f'E0_base_s{s}',imgsz=sz,P=r.box.mp,R=r.box.mr,mAP50=r.box.map50,mAP50_95=r.box.map,**{f'AP50_95_{k}':v for k,v in ap.items()})
        rows.append(row); print(s,sz,round(r.box.map*100,2),round(ap['Whitefly']*100,1),flush=True)
with open('pests_in_cucumber_resolution_sweep.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
