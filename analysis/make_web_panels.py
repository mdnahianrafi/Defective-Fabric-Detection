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
    import io
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=450)
    doc=fitz.open()
    page=doc.new_page(width=504,height=round(fig.get_figheight()*72))
    page.insert_image(page.rect,stream=buf.getvalue())
    doc.save(out/f"Fig{n}.pdf",deflate=True)
    Image.open(buf).convert("RGB").save(out/f"Fig{n}.tif",compression="tiff_lzw",dpi=(450,450))
    plt.close(fig)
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
