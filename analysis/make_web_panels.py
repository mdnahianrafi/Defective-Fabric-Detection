"""Run with the original author screenshots in SCREEN_DIR (default TEMP)."""
import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image
import fitz
src=Path(os.getenv("SCREEN_DIR") or os.environ["TEMP"])
out=Path(__file__).resolve().parents[1]/"figures"
out.mkdir(parents=True,exist_ok=True)
navy="#15324b"
def label(x,y,s,size=9,bold=False,color=navy):
    fig.text(x,y,s,fontsize=size,ha="center",va="center",color=color,weight="bold" if bold else "normal")
def shot(code,rect,area=None):
    ax=fig.add_axes(rect)
    im=Image.open(next(src.glob("codex-clipboard-"+code+"*.png")))
    ax.imshow(im,interpolation="none")
    if area:
        x,y,w,h=area
        ax.set_xlim(x,x+w)
        ax.set_ylim(y+h,y)
    ax.axis("off")
def save(n):
    # Keep workflow labels and arrows as vectors. Flatten only clipped evidence.
    if n == 6:
        with plt.rc_context({"pdf.fonttype":42,"svg.fonttype":"none"}):
            fig.savefig(out/"Fig6.pdf")
            fig.savefig(out/"Fig6.tif",dpi=450,pil_kwargs={"compression":"tiff_lzw"})
        plt.close(fig)
        return
    import io
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=450)
    doc=fitz.open()
    page=doc.new_page(width=504,height=round(fig.get_figheight()*72))
    page.insert_image(page.rect,stream=buf.getvalue())
    doc.save(out/f"Fig{n}.pdf",deflate=True)
    Image.open(buf).convert("RGB").save(out/f"Fig{n}.tif",compression="tiff_lzw",dpi=(450,450))
    plt.close(fig)
from matplotlib.patches import FancyBboxPatch
fig=plt.figure(figsize=(7,7.65))
flow=fig.add_axes([0,.425,1,.575])
flow.set_xlim(0,504)
flow.set_ylim(316,0)
flow.axis("off")
def box(x,y,w,h,title,detail="",tone=0):
    edge,fill=[("#23608b","#eef6fc"),("#12695f","#eaf7f3"),("#465e76","#f3f6fa"),("#964511","#fff3e7")][tone]
    flow.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=4",facecolor=fill,edgecolor=edge,lw=.85))
    flow.text(x+w/2,y+h/2-(6 if detail else 0),title,ha="center",va="center",weight="bold",fontsize=9.4,color=edge)
    if detail:
        flow.text(x+w/2,y+h/2+6,detail,ha="center",va="center",fontsize=8.65,color=navy)
def link(x,y,u,v):
    flow.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=9,color="#476177",shrinkA=0,shrinkB=.6,lw=1))
box(3,2,175,34,"Upload a fabric photo","JPG, PNG or WebP")
box(190,2,311,34,"Select one detector","YOLO26n, Faster R-CNN or RF-DETR Nano")
for x in (90,346): link(x,36,x,49)
box(3,49,498,32,"Browser: Inspect photo","Send the photograph and model identifier to the local Flask server via POST /inspect")
for x in (124,380): link(x,81,x,94)
box(3,94,242,35,"Prepare the image","Check format and size, orient and convert to RGB",1)
box(259,94,242,35,"Baseline checkpoints","YOLO and Faster R-CNN (.pt), RF-DETR (.ckpt)",2)
for x in (124,380): link(x,129,x,142)
box(3,142,242,32,"Resize and pad","Preserve proportions on a 640 × 640 canvas",1)
box(259,142,242,32,"Load the selected model","Reuse the model if it is already in memory",2)
for x in (124,380): link(x,174,x,187)
box(3,187,498,33,"Run the detector on the local CPU","Map boxes back to the photo, discard invalid boxes and retain up to 100 scores of 25% or higher",1)
link(252,220,252,232)
box(3,232,498,28,"Return the image preview, boxes, labels and scores to the browser",tone=2)
for x in (124,380): link(x,260,x,278)
box(3,278,242,34,"At least one box   /   Potential defect","Show numbered boxes and confidence scores",3)
box(259,278,242,34,"No boxes   /   No defect flagged","Review the photo for missed defects",2)
for j,(key,text) in enumerate([("c80f5657","A   YOLO26n  /  Colored marks"),("434b1984","B   RF-DETR Nano  /  Red spill")]):
    label(.25+.5*j,.395,text,9,True)
    shot(key,[.003+.5*j,.003,.494,.372])
save(6)
fig=plt.figure(figsize=(7,5.55))
for j,(key,area,title,detail) in enumerate([
 ("9a377de5",(299,235,528,528),"A   YOLO26n","Hole and button hike"),
 ("44c2bec5",(411,253,528,528),"B   Faster R-CNN","Button hike and stain"),
 ("e41abe97",(441,298,528,528),"C   RF-DETR Nano","Button hike and broken button"),
 ("ce8c4885",(431,339,388,527),"D   Faster R-CNN","Stain on a clean pattern"),
 ("79654989",(397,186,528,528),"E   Faster R-CNN","Broken button plus extra labels"),
 ("a4b090f3",(333,247,620,465),"F   Faster R-CNN","Several marks flagged")]):
    x=(j%3+.5)/3
    y=.5 if j<3 else 0
    label(x,y+.463,title,9,True)
    shot(key,[x-.159,y+.066,.318,.366],area)
    label(x,y+.034,detail,7.6)
save(7)
