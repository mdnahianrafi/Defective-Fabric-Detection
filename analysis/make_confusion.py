"""Rebuild photo-level confusion matrices from archived detector outputs."""
import csv
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1] / "evidence/study3"
out = Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
out.mkdir(exist_ok=True, parents=True)
refs = [r for r in json.loads((root/"reference.json").read_bytes())["items"] if r["split"]=="panel"]
with (root/"photos.csv").open(newline="") as f:
    check = {(r["run"],r["case"]):int(r["flagged"]) for r in csv.DictReader(f)}
fig, axes = plt.subplots(2,3,figsize=(7.6,4.95))
fig.subplots_adjust(left=.098,right=.997,top=.91,bottom=.107,hspace=.49,wspace=.42)
models = [("YOLO26n","YOLO26n"),("FasterRCNN_ResNet50_FPN_v2","Faster R-CNN"),("RF_DETR_Nano","RF-DETR Nano")]
for i,arm in enumerate(["baseline","diverse"]):
    for j,(name,title) in enumerate(models):
        run = f"{name}_20261213_{arm}"
        pred = json.loads((root/run/"predictions.json").read_bytes())
        counts = np.zeros((2,2),dtype=int)
        for r in refs:
            case = r["case"]
            flag = int(any(b["score"]>=.25 for b in pred[case]))
            assert flag == check[run,case], (run,case)
            counts[int(bool(r["boxes"])),flag] += 1
        assert counts.sum(axis=1).tolist()==[18,10]
        print(run,counts.tolist())
        rates = counts / counts.sum(axis=1,keepdims=True)
        ax = axes[i,j]
        ax.imshow(rates,cmap="Blues",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(f"{title} · {arm.capitalize()}",fontsize=10,weight="bold",pad=7)
        ax.set_xticks([0,1],["Clean","Defective"])
        ax.set_yticks([0,1],["Clean","Defective"])
        ax.tick_params(length=0,labelsize=9)
        if not j: ax.set_ylabel("True class",fontsize=9)
        if i: ax.set_xlabel("Predicted class",fontsize=9)
        ax.spines[:].set_visible(False)
        for (y,x),v in np.ndenumerate(rates):
            color = "white" if v>.6 else "#092949"
            ax.text(x,y-.11,str(counts[y,x]),ha="center",va="center",color=color,fontsize=12,weight="bold")
            ax.text(x,y+.15,f"({v:.1%})",ha="center",va="center",color=color,fontsize=9)
for ext in ["pdf","png","tif"]:
    opts = dict(pil_kwargs={"compression":"tiff_lzw"}) if ext=="tif" else {}
    fig.savefig(out/("Confusion."+ext),dpi=450,bbox_inches="tight",pad_inches=.05,**opts)
