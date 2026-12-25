"""Figure 1. Fabric defect detection workflow."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,Ellipse,Circle


def methodology():
    ink='#182f42'; teal='#00776d'; blue='#226399'; gold='#aa510c'; white='#ffffff'
    fig=plt.figure(figsize=(12,11.7))
    ax=fig.add_axes([0,0,1,1],xlim=(0,1200),ylim=(1170,0))
    ax.axis('off')
    def text(x,y,s,size=16,b=False,c=ink):
        ax.text(x,y,s,ha='center',va='center',fontsize=size,weight='bold' if b else 'normal',color=c,linespacing=1.25)
    def box(x,y,w,h,c=ink,fill=white,r=15,lw=1.5):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',edgecolor=c,facecolor=fill,lw=lw))
    def line(xs,ys,c=ink,lw=1.6):
        ax.plot(xs,ys,color=c,lw=lw,solid_capstyle='round',zorder=2)
    def arrow(x,y,X,Y):
        ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',mutation_scale=17,lw=1.6,color=ink,shrinkA=0,shrinkB=1))
    def group(y,h,s,w):
        box(12,y,1176,h)
        ax.add_patch(Rectangle((600-w/2,y-8),w,16,color=white,zorder=3))
        text(600,y,s,18,True)
    def dot(x,y,r,color=teal,fill=white):
        ax.add_patch(Circle((x,y),r,ec=color,fc=fill,lw=1.8,zorder=3))
    def tile(x,y,w,h,c):
        box(x,y,w,h,c,white,2,1.7)
    # Source and preparation icons
    for y in [65,49,33]:
        ax.add_patch(Ellipse((155,y),76,21,ec=ink,fc='#9dded4',lw=1.6))
        ax.add_patch(Rectangle((117,y-16),76,16,fc='#9dded4'))
        for x in [117,193]:line([x,x],[y-16,y])
        ax.add_patch(Ellipse((155,y-16),76,21,ec=ink,fc='#e6f6f3',lw=1.6,zorder=2))
    box(408,14,88,59,ink,white,6)
    line([412,435,452,468,492],[62,38,54,34,57],blue)
    dot(429,26,5,gold,'#ffd495')
    tile(454,24,28,31,teal)
    for x in [704,717]:box(x,14+(x-704),65,45,ink,'#eaf3fc',4)
    dot(777,52,18,teal)
    line([790,806],[65,81],teal,3)
    for x in [1024,1082]:
     for y in [12,70]:
        line([x,x,x+(12 if x==1024 else -12)],[y+(12 if y==12 else -12),y,y],blue,2.6)
    box(1029,26,48,30,ink,'#d4e7f9',2)
    for x,title,detail,n in [
        (155,'Image inventory','Four source collections','6,061 distinct images'),
        (452,'Eligibility review','Check labels and boxes','1,018 per condition'),
        (749,'Overlap screening','Review related views','421 withheld per set'),
        (1053,'Image preparation','Resize and pad (640 × 640)','597 per condition')]:
        text(x,104,title,15,True)
        text(x,135,detail,12)
        text(x,164,n,14,True,teal)
    for x in [305,600,900]:arrow(x-51,48,x+51,48)
    arrow(1053,184,1053,209)
    group(210,159,'Training sets   •   597 photos per condition',680)
    text(600,243,'582 shared photos (defective / clean)     Islam 351 / 5     Pathirana 173 / 36     Liu 0 / 17 lattice',14)
    for x,c,title,sub in [(62,blue,'Baseline · lattice','582 shared + 15 clean Liu lattice photos'),(632,teal,'Diverse · mixed textures','582 shared + 15 clean Liu prints')]:
        box(x,266,506,81,c,'#f6fafd' if c==blue else '#f2faf8',10)
        for i in range(4):
            if c==blue:
                line([x+29+i*15]*2,[284,329],c)
                line([x+29,x+74],[284+i*15]*2,c)
            else:
                for j in range(4):dot(x+29+i*15,284+j*15,3,c,c) if (i+j)%2==0 else None
        text(x+280,290,title,17,True,c)
        text(x+286,323,sub,13)
    arrow(600,369,600,388)
    group(406,144,'Detector training under both conditions',650)
    for x,c,name,sub in [(210,blue,'YOLO26n','Single-stage detector'),(600,teal,'Faster R-CNN','Two-stage detector'),(990,gold,'RF-DETR Nano','Transformer detector')]:
        X=x-130
        if c==blue:
            for i in range(4):
                line([X+i*16]*2,[456,504],c,1.15)
                line([X,X+48],[456+i*16]*2,c,1.15)
            tile(X+9,465,27,22,ink)
        elif c==teal:
            tile(X,457,52,45,ink);tile(X+6,462,19,19,c);tile(X+23,473,23,21,c)
        else:
            for y in [458,480,502]:
                for z in [466,494]:line([X,X+46],[y,z],c,1.1)
                dot(X,y,5,c)
            for z in [466,494]:dot(X+46,z,6,c,'#ffebd3')
        text(x+34,463,name,17,True,c)
        text(x+34,499,sub,14)
    for x in [404,796]:line([x,x],[444,516],'#bacad1',1)
    arrow(600,550,600,576)
    group(593,108,'Model prediction',280)
    text(600,625,'Each trained detector receives the photograph without reference annotations.',15)
    for x,lab,c in [(210,'Bounding boxes',blue),(600,'Defect classes',teal),(990,'Confidence scores',gold)]:
        X=x-130
        if x==210:
            tile(X,653,34,25,c)
            tile(X+9,659,15,12,c)
        elif x==600:
            line([X,X+20,X+35,X+20,X,X],[654,654,666,678,678,654],c,2)
            dot(X+9,666,3,c)
        else:
            for i in range(3):
                ax.add_patch(Rectangle((X+i*12,677-8*(i+1)),8,8*(i+1),fc=c))
        text(x+27,666,lab,16,True,c)

    arrow(600,701,600,728)
    group(746,193,'Calibration and evaluation',413)
    text(600,781,'Training, calibration, development and texture sets share no file hashes or recorded groups',14)
    for i,(title,n,sub) in enumerate([
        ('Calibration','Pathirana','Select score thresholds'),
        ('Development','Pathirana','Assess stain detection'),
        ('Texture check','Clean Liu fabrics','Lattice and printed patterns'),
        ('External check','Post hoc comparison','BDFD9, ISL-Knit and\nStitchingNet-Seg')]):
        x=30+i*289
        c=teal if i==3 else blue
        box(x,808,272,116,c,'#f3faf8' if i==3 else '#f6fafd',9)
        text(x+136,831,title,15,True,c)
        text(x+136,863,n,14,True)
        text(x+136,900,sub,12)
    arrow(600,939,600,965)
    group(982,169,'Performance evaluation and model comparison',735)
    text(600,1015,'Compare both training conditions within each detector at the shared seed',15)
    for i,(title,sub) in enumerate([('Photo decisions','Precision, recall, F1, accuracy\nand AUROC'),('Defect localization','Box matches at IoU ≥ 0.50\nand class-specific AP'),('Error analysis','False alarms, missed defects\nand changes by source')]):
        text(208+i*392,1060,title,16,True,teal)
        text(208+i*392,1106,sub,14)
    for x in [404,796]:line([x,x],[1042,1131],'#bacad1',1)
    return fig

def export(output):
    output.mkdir(parents=True, exist_ok=True)
    fig = methodology()
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(output/"Fig1.pdf")
    fig.savefig(output/"Fig1.png",dpi=450)
    fig.savefig(output/"Fig1.tif",dpi=450,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("figures"))
    export(p.parse_args().output)






