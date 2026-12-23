"""Figure 1: reproducible five-phase methodology (Matplotlib only)."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def methodology():
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(7.6, 5.13), dpi=160, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(810, 0))
        ax.axis("off")
        ink = "#183147"
        blue, teal, ochre, navy, purple = "#226987", "#287664", "#98602B", "#314D70", "#63528D"
        checks = []
        def box(x, y, w, h, fill, edge="none", radius=8):
            return ax.add_patch(FancyBboxPatch((x,y),w,h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=fill, edgecolor=edge, linewidth=.85))
        def label(x, y, s, width, height, size=9, color=ink, bold=False):
            t = ax.text(x,y,s,ha="center",va="center",fontsize=size,
                        color=color,weight="bold" if bold else "normal",linespacing=1.25)
            checks.append((t,width,height))
        def phase(x,y,w,h,title,c):
            box(x,y,w,h,"#F5F8FA",c)
            box(x,y,w,48,c,radius=8)
            label(x+w/2,y+24,title,w-18,45,10,"white",True)
        def node(x,y,w,h,s,c=None,size=8.5,bold=False):
            box(x,y,w,h,"white","#D6E1E8",5)
            label(x+w/2,y+h/2,s,w-14,h-7,size,c or ink,bold)
        def arrow(a,b,c=ink):
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,
                       color=c,linewidth=1.3,shrinkA=0,shrinkB=0))
        # Phase 1: archive inventory, not the final training corpus.
        phase(8,8,374,344,"1. Data collection",blue)
        node(24,69,165,65,"Islam\n2,468",blue,9,True)
        node(201,69,165,65,"Pathirana\n458",blue,9,True)
        node(24,145,165,65,"AITEX\n106",blue,9,True)
        node(201,145,165,65,"Liu / FID\n2,896",blue,9,True)
        label(195,243,"5,928 original file paths",346,38,9.5,blue,True)
        node(24,272,342,62,"5,921 distinct + 140 clean\nAITEX strips = 6,061 distinct files",size=8.5)
        # Phase 2: preserve provenance, annotate, hold uncertain material.
        phase(413,8,374,344,"2. Annotation review",teal)
        node(429,69,342,60,"Review labels, boxes\nand masks",teal,8.5,True)
        node(429,140,342,76,"Check SHA-256, visual similarity\nand related garment views")
        node(429,227,342,66,"Hold 30 disputes and\n122 linked photographs")
        label(600,321,"128 historical references held",346,42,8.5,teal,True)
        # Phase 3: separate roles; calibration and evaluation are not training.
        phase(818,8,374,344,"3. Data preparation",ochre)
        node(834,69,342,53,"1,018 - 421 held = 597",ochre,8.5,True)
        for i,s in enumerate(("Training: 597 per condition","Calibration: 30 Pathirana",
                              "Evaluation: 28 Pathirana","Clean-texture check: 22 Liu")):
            node(834,132+i*38,342,32,s,size=8)
        label(1005,320,"Orient RGB input; pad to 640 x 640\nand map reference boxes",346,54,8)
        # Phase 4: paired intervention and completed fits.
        phase(8,403,575,398,"4. Training and model comparison",navy)
        label(295.5,474,"582 common photographs + 15 clean Liu photos",548,38,9.2,navy,True)
        node(24,501,263,64,"Baseline\n15 lattice photos",navy,9,True)
        node(304,501,263,64,"Diverse\n15 printed photos",navy,9,True)
        label(295.5,593,"524 defective + 73 clean per condition",548,40,9)
        for i,s in enumerate(("YOLO26n: 3 pairs / 6 runs","Faster R-CNN: 1 pair / 2 runs",
                              "RF-DETR Nano: 1 pair / 2 runs")):
            node(24,618+i*42,543,36,s,size=8.6)
        label(295.5,771,"10 of 18 runs completed; 50 epochs each",548,40,8.8,navy,True)
        # Phase 5: keep the external baseline-only check distinct.
        phase(617,403,575,398,"5. Prediction and evaluation",purple)
        node(633,467,543,55,"Photo only: predict box, class and confidence",purple,9,True)
        node(633,533,263,54,"Score >= 0.25\nDefect alert",purple,8.3,True)
        node(913,533,263,54,"Score below 0.25\nNo alert",purple,8.3,True)
        node(633,601,543,87,"Development: 28 Pathirana (20 stain boxes)\n22 clean Liu; fixed and calibrated cutoffs\nPhoto metrics, AUROC and IoU >= 0.50",size=8.3)
        node(633,699,543,88,"Exploratory external check: 164 photographs\nBDFD9 (44), ISL-Knit (40), StitchingNet-Seg (80)\nBaseline only; no retraining",purple,8.2,True)
        arrow((382,180),(413,180),blue)
        arrow((787,180),(818,180),teal)
        ax.plot([1005,1005,295.5],[352,378,378],color=ochre,lw=1.3)
        arrow((295.5,378),(295.5,403),ochre)
        arrow((583,602),(617,602),navy)
        fig.canvas.draw()
        for t,w,h in checks:
            bounds=t.get_window_extent()
            if bounds.width > w*fig.bbox.width/1200 or bounds.height > h*fig.bbox.height/810:
                raise ValueError(f"Label exceeds its allocated area: {t.get_text()}")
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






