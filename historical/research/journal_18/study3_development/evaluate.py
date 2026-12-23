"""Score exported predictions against the fixed descriptive development panel."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"colab"))
from photo_metrics import photo_metrics, photo_verdict


def iou(a, b):
    intersection = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return intersection/(area-intersection)


def matched(boxes, references, threshold, typed=False):
    available = set(range(len(references)))
    total = 0
    for b in boxes:
        if (typed and b["type"]!="visible_stain") or not available:
            continue
        hit, _, index = max((iou(b["xyxy"],references[j]),-j,j) for j in available)
        if hit>=threshold:
            available.remove(index)
            total += 1
    return total


def score(export):
    snapshot = json.loads((HERE/"panel_snapshot.json").read_bytes())
    manifest = HERE/"development_panel.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=snapshot["sha256"][manifest.name]:
        raise ValueError("Panel differs from the saved snapshot")
    with manifest.open(encoding="utf8",newline="") as handle:
        panel = list(csv.DictReader(handle))
    by_case = {r["case"]:r for r in export}
    if len(by_case)!=len(export) or set(by_case)!={r["case"] for r in panel}:
        raise ValueError("Supply exactly one completed result for each panel case")
    label_path = HERE.parents[1]/"step8/reconciliation_821m/classes.json"
    labels = set(json.loads(label_path.read_bytes()))
    truth, decisions = {}, {}
    images = []
    positive = total_references = 0
    for r in panel:
        case = r["case"]
        p = by_case[case]
        if p["sha256"]!=r["sha256"]:
            raise ValueError(f"Wrong source identity for {case}")
        v = photo_verdict(case,p["boxes"],completed=p["completed"],width=int(r["width"]),
                          height=int(r["height"]),labels=labels,threshold=snapshot["confidence"],
                          limit=snapshot["maximum_detections"])
        refs = json.loads(r["xyxy"])
        positive += bool(refs)
        total_references += len(refs)
        truth[case] = "defective" if refs else "non-defective"
        decisions[case] = v["verdict"]
        images.append(dict(**v,truth=truth[case],reference_boxes=len(refs),
            matched=matched(v["detections"],refs,snapshot["localization_iou"]),
            matched_stain=matched(v["detections"],refs,snapshot["localization_iou"],typed=True)))
    summary = photo_metrics(truth,decisions)
    count = sum(r["matched"]>0 for r in images)
    typed_count = sum(r["matched_stain"]>0 for r in images)
    box_count = sum(r["matched"] for r in images)
    summary.update(localized_photos=count,localized_photo_recall=count/positive,
        correctly_typed_localized_photos=typed_count,matched_boxes=box_count,
        reference_boxes=total_references,box_recall=box_count/total_references)
    return dict(summary=summary,images=images)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("report",type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Use a new report path")
    results = score(json.loads(args.predictions.read_bytes()))
    args.report.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
