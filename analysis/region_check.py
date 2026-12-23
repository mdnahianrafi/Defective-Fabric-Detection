"""Read publisher boxes and verify image-level and region-level alarm counts."""
from pathlib import Path
import csv,json,sys
from zipfile import ZipFile
from collections import Counter,defaultdict
root=Path(__file__).resolve().parents[1]/'evidence'
out=root/'external'
def iou(a,b):
    def area(x):return max(0,x[2]-x[0])*max(0,x[3]-x[1])
    overlap=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return overlap/(area(a)+area(b)-overlap)
if len(sys.argv)>1:
    with ZipFile(sys.argv[1]) as z, (root/'bdfd9_visual_screen.csv').open() as f:
        boxes={}
        for r in csv.DictReader(f):
            if r['visual_status']!='conservative positive shortlist':continue
            name='BDFD9_v3/'+r['source_split']+'/labels/'+Path(r['image']).stem+'.txt'
            k,x,y,w,h=map(float,z.read(name).decode().split())
            assert k=={'hole':1,'visible_stain':4}[r['candidate_class']]
            boxes[r['sha256']]=[x-w/2,y-h/2,x+w/2,y+h/2]
        assert len(boxes)==44
        (out/'reference_boxes.json').write_text(json.dumps(boxes,indent=1))
boxes=json.loads((out/'reference_boxes.json').read_text())
summary=[]
for key in ('yolo','faster','rf'):
    groups=defaultdict(list)
    for tag,n in [('local',124),('knit',40)]:
        file=out/f'{tag}_{key}.jsonl'
        records=[json.loads(line) for line in file.read_text().splitlines()]
        assert len(records)==n, (n,len(records))
        selection=json.loads((out/f"{tag}_selection.json").read_text())
        assert [[r[k] for k in ('source','label','name','sha256')] for r in records]==selection
        for r in records:
            source=r['source']
            group=r['label']
            if source=='StitchingNet' and group!='0. Normal':group='sewing'
            ds=r['detections']
            loc=typed=None
            if source=='BDFD9':
                matches=[b for b in ds if iou(b['box'],boxes[r['sha256']])>=.5]
                loc=int(bool(matches))
                typed=int(any(b['label']==group.replace('_',' ') for b in matches))
            groups[(source,group)].append((int(bool(ds)),loc,typed))
    for (source,group),items in groups.items():
        row=[key,source,group,len(items)]+[sum(v) if None not in v else '' for v in zip(*items)]
        print(*row)
        summary.append(row)
with (out/'summary.csv').open('w',newline='') as stream:
    w=csv.writer(stream)
    w.writerow(['detector','source','group','photos','alerts','localized','typed_localized'])
    w.writerows(summary)
