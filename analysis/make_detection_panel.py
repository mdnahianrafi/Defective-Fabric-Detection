"""Plot Fig 5 using the private Study 3 input bundle and archived baseline outputs."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps
from metrics import hits

DATA = Path(__file__).resolve().parents[1] / "evidence/study3"
MODELS = {"YOLO26n": "YOLO26n", "Faster R-CNN": "FasterRCNN_ResNet50_FPN_v2",
          "RF-DETR Nano": "RF_DETR_Nano"}
CASES = ("P06", "P07", "P21")


def plot(archive, output):
    refs = {r["case"]: r for r in json.loads((DATA/"reference.json").read_text())["items"]}
    preds = [json.loads((DATA/f"{name}_20261213_baseline"/"predictions.json").read_text())
             for name in MODELS.values()]
    fig = plt.figure(figsize=(7.2, 5.45), dpi=450)
    with zipfile.ZipFile(archive) as z:
        manifest = {r["case"]: r for r in json.loads(z.read("manifest.json"))["items"]}
        for row, case in enumerate(CASES):
            r = refs[case]
            src = manifest[case]
            raw = z.read(src["file"])
            if (hashlib.sha256(raw).hexdigest() != src["sha256"] or
                    any(src[k] != r[k] for k in ("width","height","boxes","target","split"))):
                raise ValueError(f"Source mismatch for {case}")
            photo = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            w,h = photo.size
            assert (w,h) == (r["width"],r["height"]) and w/h == 4/3
            for col, title in enumerate(["Reference", *MODELS]):
                x, y = .002 + col*.251, .673 - row*.309
                ax = fig.add_axes([x, y, .241, .241*7.2*.75/5.45])
                ax.imshow(photo, extent=(0,w,h,0))
                ax.axis("off")
                color = "#00efbd" if not col else "#ff9b17"
                if row == 0:
                    ax.set_title(title, fontsize=10, weight="bold", pad=7,
                                 color="#00695c" if not col else "#152d48")
                if col:
                    items = sorted(preds[col-1][case],key=lambda b:-b["score"])
                    kept = [b for b in items if b["score"] >= .25]
                    assert all(b["label"] == "visible_stain" for b in kept)
                    boxes = [b["xyxy"] for b in kept]
                    matches = sum(hits(r,kept))
                    status = (f"{matches}/{len(r['boxes'])} matched" if r["boxes"]
                              else "False alarm" if boxes else "No alarm")
                    score = max((b["score"] for b in items),default=0)
                    label = f"{status}  ·  {score:.3f}"
                    print(case,title,label,len(boxes))
                else:
                    boxes = r["boxes"]
                    label = case + "   " + {0:"Clean",1:"1 stain",4:"4 stains"}[len(boxes)]
                for a,b,c,d in boxes:
                    for width,edge in [(2.45,"#101c2b"),(1.35,color)]:
                        ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,ec=edge,lw=width))
                ax.text(.5,-.115,label,ha="center",va="center",transform=ax.transAxes,
                        fontsize=8,weight="normal" if col else "bold",color="#112840")
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"Fig5.pdf",dpi=450)
    fig.savefig(output/"Fig5.png",dpi=450)
    with Image.open(output/"Fig5.png") as im:
        im.convert("RGB").save(output/"Fig5.tif",compression="tiff_lzw",dpi=(450,450))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    plot(args.archive,args.output)
