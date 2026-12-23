"""Development only. Run alongside the extracted pilot data."""
from pathlib import Path
import json
import time


def area(b):
    x,y,X,Y = b
    return max(0,X-x)*max(0,Y-y)


def overlap(a,b):
    return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])


def iou(a,b):
    inter = overlap(a,b)
    return inter/(area(a)+area(b)-inter)


def score(predictions, references, ignored=()):
    remaining = list(references)
    hits = alarms = 0
    top_hit = False
    for rank,(_,box) in enumerate(sorted(predictions,key=lambda p:-p[0])):
        best = max(remaining,key=lambda b:iou(box,b),default=None)
        if best is not None and iou(box,best)>=.5:
            remaining.remove(best)
            hits += 1
            top_hit |= rank == 0
        elif not any(overlap(box,b)>=.5*area(box) for b in ignored):
            alarms += 1
    return top_hit,hits,len(remaining),alarms


def pilot():
    import torch
    import ultralytics
    from ultralytics import YOLO
    folder = Path(__file__).resolve().parent
    config = folder/'data.yaml'
    names = json.loads((folder/'classes.json').read_bytes())
    assert names[0]=='Broken_button'
    config.write_text(f"path: {folder.as_posix()}\ntrain: images/train\nval: images/val\nnames: {json.dumps(names)}\n")
    print(torch.__version__,ultralytics.__version__)
    model = YOLO("yolo26n.pt")
    start = time.monotonic()
    model.train(data=str(config),epochs=1,batch=4,imgsz=640,workers=0,
                seed=20261213,device=0 if torch.cuda.is_available() else "cpu",
                mosaic=0,plots=False,amp=False)
    fitted = YOLO(str(model.trainer.last))
    results = fitted.predict(str(folder/"images/val"),conf=.001,imgsz=640,classes=[0])
    assert len(results)==len(list((folder/"images/val").glob("*.jpg")))
    for r in results:
        lines = (folder/"labels/val"/Path(r.path).with_suffix(".txt").name).read_text().splitlines()
        refs = []
        for line in lines:
            cls,x,y,w,h = map(float,line.split())
            if cls != 0:
                continue
            refs.append([(x-w/2)*640,(y-h/2)*640,(x+w/2)*640,(y+h/2)*640])
        if refs:
            print(Path(r.path).name,score(zip(r.boxes.conf.tolist(),r.boxes.xyxy.tolist()),refs))
    print("seconds",time.monotonic()-start,"peak CUDA bytes",
          torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None)


if __name__ == "__main__":
    pilot()
