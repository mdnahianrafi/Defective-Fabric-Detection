"""Figure 5B. Frozen Faster R-CNN predictions on three training images."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor
from PIL import Image, ImageOps
from matplotlib.patches import Rectangle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "FasterRCNN_ResNet50_FPN_v2_20261213_baseline"


@torch.inference_mode()
def draw(bundle, results, output):
    receipt = Path(__file__).resolve().parents[1]/"evidence/study3"/RUN/"complete.json"
    proof = json.loads(receipt.read_text())
    with zipfile.ZipFile(results) as z:
        member, = [k for k in z.namelist() if k.endswith(RUN+"/last.pt")]
        data = z.read(member)
    if hashlib.sha256(data).hexdigest() != proof["hashes"]["last.pt"]:
        raise ValueError("Checkpoint mismatch")
    state = torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    assert state["epoch"] == 50
    model = fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=9,
            min_size=640,max_size=640,box_score_thresh=.001,box_detections_per_img=100)
    model.load_state_dict(state["model"])
    model.eval()
    fig = plt.figure(figsize=(7.2,1.62))
    record = dict(run=RUN,checkpoint=proof["hashes"]["last.pt"],torch=torch.__version__,
                  torchvision=torchvision.__version__,split="train",cutoff=.25,examples={})
    with bundle.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=proof["inputs"]:
            raise ValueError("Input bundle mismatch")
    with zipfile.ZipFile(bundle) as z:
        manifest = json.loads(z.read("manifest.json"))
        for i,case in enumerate(["T148","Q11","T018"]):
            r = next(r for r in manifest["items"] if r["case"]==case)
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(r["file"])))).convert("RGB")
            assert r["split"]=="train" and im.size==(640,640)
            p = model([to_tensor(im)])[0]
            kept = [dict(label=manifest["classes"][int(c)-1],score=float(s),xyxy=b.tolist())
                    for b,s,c in zip(p["boxes"],p["scores"],p["labels"]) if s>=.25]
            record["examples"][case]=dict(target=r["target"],reference=r["boxes"],kept=kept,
                                         maximum=float(p["scores"].max()) if len(p["scores"]) else 0)
            print(case,record["examples"][case])
            for j in range(2):
                ax = fig.add_axes([.004+i*.334+j*.16,.18,.152,.152*7.2/1.62])
                ax.imshow(im,extent=(0,640,640,0))
                ax.axis("off")
                ax.set_title("Faster R-CNN" if j else "Reference",fontsize=8.8,weight="bold",
                             color="#152d48" if j else "#00695c")
                boxes = [b["xyxy"] for b in kept] if j else r["boxes"]
                for a,b,c,d in boxes:
                    for lw,col in [(2.5,"#101c2b"),(1.4,"#ff9b17" if j else "#00efbd")]:
                        ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,ec=col,lw=lw))
                label = case+"\n"+r["target"].replace("_"," ").capitalize()
                if j:
                    label = ", ".join(b["label"].replace("_"," ")+"\n%.4f"%b["score"] for b in kept) or "No alarm\n(max %.3f)"%record["examples"][case]["maximum"]
                ax.text(.5,-.04,label,transform=ax.transAxes,ha="center",va="top",fontsize=8,color="#112840")
    output.mkdir(exist_ok=True,parents=True)
    fig.savefig(output/"S1_Fig.pdf",dpi=450)
    fig.savefig(output/"S1_Fig.png",dpi=450)
    (output/"S1_training_examples.json").write_text(json.dumps(record,indent=2))
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("bundle","results","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    draw(args.bundle,args.results,args.output)

