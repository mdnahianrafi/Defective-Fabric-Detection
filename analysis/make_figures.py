"""Make PLOS figure files from the frozen Study 3 evidence; no images are downloaded."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
with (ROOT/"evidence/study3/metrics.csv").open(encoding="utf8") as f:
    records=list(csv.DictReader(f))
ap=argparse.ArgumentParser()
ap.add_argument("--output",type=Path,default=ROOT/"figures")
out=ap.parse_args().output
out.mkdir(parents=True,exist_ok=True)
DARK="#183147"; GRAY="#496277"; BLUE="#226987"; GREEN="#2f755f"; OCHRE="#9b501c"; GRID="#d6e0e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"text.color":DARK,"axes.labelcolor":DARK,
                     "xtick.color":DARK,"ytick.color":DARK,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"savefig.facecolor":"white"})

def save(fig, number):
    name=out/f"Fig{number}"
    fig.savefig(name.with_suffix(".pdf"))
    fig.savefig(name.with_suffix(".tif"),dpi=450,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


def diagram(height):
    fig, ax = plt.subplots(figsize=(7.2, height))
    fig.subplots_adjust(left=.012, right=.988, top=.99, bottom=.01)
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")
    return fig, ax

def checked_save(fig, entries, number):
    # Guard typography against overflowing the node rectangles at export size.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for box, *labels in entries:
        bounds = box.get_window_extent(renderer)
        for label in labels:
            occupied = label.get_window_extent(renderer)
            if not (bounds.x0 <= occupied.x0 <= occupied.x1 <= bounds.x1
                    and bounds.y0 <= occupied.y0 <= occupied.y1 <= bounds.y1):
                raise ValueError(f"Text exceeds box in Fig {number}: {label.get_text()}")
    save(fig, number)

from methodology import methodology
workflow = methodology()
workflow.savefig(out / "Fig1.png", dpi=450)
save(workflow, 1)

# Figure 2 uses the full text width so the labels stay legible in print.
fig, ax = diagram(3.24)
entries = []


def band(left, bottom, width, height, fill, text, size, bold=False, color=DARK):
    rect = Rectangle((left,bottom),width,height,fc=fill,ec="none")
    ax.add_patch(rect)
    label = ax.text(left+width/2,bottom+height/2,text,ha="center",va="center",
                    fontsize=size,color=color,weight="bold" if bold else "normal",
                    linespacing=1.26)
    entries.append((rect,label))


def arrow(x, top, bottom, color=GRAY):
    ax.annotate("", (x,bottom), (x,top), arrowprops=dict(
        arrowstyle="-|>",lw=1.25,color=color,shrinkA=0,shrinkB=0,mutation_scale=10))


band(0,.865,1,.135,DARK,"RGB photograph   /   Correct orientation, resize and pad to 640 × 640",9.8,True,"white")
paths = [
    ("YOLO26n",BLUE,"#eaf3f8","Multiscale feature maps","Predict classes and boxes\nat each candidate location"),
    ("Faster R-CNN",GREEN,"#e8f4ef","ResNet-50 feature pyramid","Propose regions, classify\nand refine their boxes"),
    ("RF-DETR Nano",OCHRE,"#fcf1e8","Visual features and queries","Predict a class and box\nfor each object query"),
]
for i,(name,color,fill,features,prediction) in enumerate(paths):
    left = i*.34
    mid = left+.16
    arrow(mid,.865,.798,color)
    band(left,.688,.32,.11,color,name,10.6,True,"white")
    band(left,.565,.32,.123,fill,features,9.1)
    band(left,.392,.32,.173,fill,prediction,9.1)
    arrow(mid,.587,.544,color)
    arrow(mid,.392,.326,color)
band(0,.21,1,.116,"#e6edf3","Per detector   /   Map up to 100 scored boxes back to the original photograph",9.1,True)
for left,title,detail in [(0,"Photo decision","Compare the highest score with the cutoff"),
                          (.51,"Defect localization","Match boxes one to one at IoU ≥ 0.50")]:
    arrow(left+.245,.21,.153)
    band(left,.073,.49,.08,"#f0f4f7",title,9.8,True)
    band(left,0,.49,.073,"#f0f4f7",detail,8.4)
fig.savefig(out/"Fig2.png",dpi=450)
checked_save(fig,entries,2)

basemodels=["YOLO26n","FasterRCNN_ResNet50_FPN_v2","RF_DETR_Nano"]
def row(model,arm,point):
    return next(r for r in records if (r["model"],r["seed"],r["arm"],r["point"])==(model,"20261213",arm,point))
runs=[row(model,"baseline","0.25") for model in basemodels]
fig,axs=plt.subplots(1,3,figsize=(7.2,6.25),sharey=True)
fig.subplots_adjust(left=.22,right=.985,bottom=.615,top=.895,wspace=.30)
for ax,key,count,den,title in zip(axs,["false_alarm","localized","box_recall"],["FP","TP","box_hits"],[18,10,20],["Clean photos flagged","Stained photos localized","Stain boxes matched"]):
    v=[float(r[key]) for r in runs]
    ax.barh(range(3),v,color=[BLUE,OCHRE,GREEN],height=.46)
    ax.set_title(title,weight="bold",fontsize=8.3,pad=10)
    ax.set(xlim=(0,1.23),yticks=[0,1,2],yticklabels=["YOLO26n","Faster R-CNN","RF-DETR Nano"])
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xticks([0,.5,1])
    ax.grid(axis="x",color=GRID,lw=.6);ax.set_axisbelow(True)
    for j,value in enumerate(v):
        k=round(value*den)
        ax.text(value+.025,j,f"{k}/{den}",va="center",fontsize=8,color=DARK)
    ax.tick_params(axis="y",length=0)
axs[0].invert_yaxis()
fig.text(.015,.966,"A   Baseline errors and localization",weight="bold",size=10)
fig.text(.015,.48,"B   Photo accuracy by training condition",weight="bold",size=10)
ax=fig.add_axes([.22,.095,.75,.34])
for arm,offset,color in [("baseline",-.19,BLUE),("diverse",.19,OCHRE)]:
    for j,model in enumerate(basemodels):
        r=row(model,arm,"0.25")
        correct=int(r["TP"])+int(r["TN"])
        pct=float(r["accuracy"])
        assert abs(correct/28-pct)<1e-8
        y=j+offset
        ax.barh(y,pct,height=.32,color=color,label=arm.capitalize() if j==0 else None)
        ax.text(pct-.015,y,f"{pct:.1%}  ({correct}/28)",color="white",ha="right",va="center",size=8,weight="bold")
ax.set(yticks=range(3),yticklabels=["YOLO26n","Faster R-CNN","RF-DETR Nano"],xlim=(0,1),xticks=[0,.25,.5,.75,1])
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.grid(axis="x",color=GRID,lw=.6)
ax.set_axisbelow(True)
ax.tick_params(axis="y",length=0)
ax.legend(loc="lower right",bbox_to_anchor=(1,1.035),ncols=2,frameon=False,fontsize=8)
fig.savefig(out/"Fig3.png",dpi=450)
save(fig,3)

fig,axs=plt.subplots(1,2,figsize=(7.2,3.0))
fig.subplots_adjust(left=.11,right=.98,bottom=.29,top=.77,wspace=.36)
points=["0.10","0.20","0.25","0.30","0.40","0.50","validation"]
for ax,key,den,title in zip(axs,["FP","localized"],[18,10],["False alarms on clean photos","Stained photos localized"]):
    for arm,col,mark in [("baseline",BLUE,"o"),("diverse",OCHRE,"s")]:
        values=[int(row(basemodels[1],arm,p)[key]) for p in points] if key=="FP" else [round(float(row(basemodels[1],arm,p)[key])*den) for p in points]
        ax.plot(range(6),values[:6],label=arm.capitalize(),c=col,marker=mark,lw=1.5,ms=4,alpha=.88)
        ax.scatter([6],values[6],marker=mark,edgecolor=col,facecolor="white",s=37,zorder=5)
    ax.axvline(5.55,color=GRID,lw=1)
    ax.set(xticks=list(range(7)),xticklabels=[".10",".20",".25",".30",".40",".50","Cal."],ylim=((0,11) if key=="FP" else (0,10.6)))
    ax.set_title(title,weight="bold",fontsize=9)
    ax.set_ylabel(f"Photos (of {den})")
    ax.set_xlabel("Score cutoff")
    ax.grid(axis="y",color=GRID,lw=.65);ax.set_axisbelow(True)
axs[0].legend(loc="upper left",frameon=False,bbox_to_anchor=(-.07,1.38),ncols=2,fontsize=8)
fig.text(.11,.055,"Cal. = arm-specific cutoff selected on calibration to attain 90% photo recall",size=8,color=GRAY)
save(fig,4)

