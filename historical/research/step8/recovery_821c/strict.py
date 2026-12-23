"""Build strict sensitivity archives by removing flagged training cases only."""
from pathlib import Path
import hashlib,zipfile,json,csv,shutil
D=Path(__file__).resolve().parent
old=D.parent/'split_821/release_1'
out=D/'strict'
out.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__
for n,h in json.loads((old/'checksums.json').read_bytes()).items():assert sha(old/n)==h
with (D/'release_alerts.csv').open() as f: omit={r['case'] for r in csv.DictReader(f)}
data=json.loads((old/'allocation.json').read_bytes())
assert len(omit)==17 and omit<={r['case'] for r in data if r['role']=='train'}
for r in data:
    if r['case'] in omit:
        r.update(role='hold',reason='8.21C indirect similarity component')
(out/'allocation.json').write_text(json.dumps(data,indent=2))
for task in ['four_class','stain']:
    with zipfile.ZipFile(old/(task+'.zip')) as z,zipfile.ZipFile(out/(task+'.zip'),'w') as w:
        for info in z.infolist():
            name=info.filename
            if name.startswith('train/') and Path(name).stem in omit: continue
            payload=z.read(name)
            if name=='train/_annotations.coco.json':
                d=json.loads(payload)
                d['images']=[im for im in d['images'] if Path(im['file_name']).stem not in omit]
                keep={im['id'] for im in d['images']}
                d['annotations']=[a for a in d['annotations'] if a['image_id'] in keep]
                payload=json.dumps(d,indent=2).encode()
                print(task,len(keep),len(d['annotations']))
            w.writestr(info,payload)
shutil.copyfile(old/'faster_data.py',out/'faster_data.py')
(out/'checksums.json').write_text(json.dumps({n:sha(out/n) for n in ['allocation.json','four_class.zip','stain.zip','faster_data.py']},indent=2))
