"""Check staged bytes only. Never write training or evaluation membership."""
from pathlib import Path
import csv,json,hashlib,zipfile
from collections import Counter

D=Path(__file__).resolve().parent
R=D.parents[1]
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
if not __debug__:
    raise RuntimeError('Enable assertions')
assert sha(R/'step7/evaluation_lock/manifest_v2.json')==json.loads((R/'methodology/multiclass_v1/protocol.json').read_bytes())['reference_sha256']
inv=rows(R/'step2/provisional_groups.csv')
original={r['sha256'] for r in inv}
options=rows(D.parent/'reconciliation_c/updated_options.csv')
assert len(inv)==5928 and len(options)==107 and all(x['authorized_for_fit']=='no' for x in options)
result={'inventory':len(inv),'options':dict(Counter(x['label'] for x in options)),'external_admitted':0}
for name,expected in [('Upload1.zip','cd3e83d9dd68f0f8c70ac0b870eb0f82e72a7343ef5a017601e1ea5c6719ea40'),('BDFD9_v3.zip','fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539')]:
    p=D/'staging'/name
    if not p.exists():
        result[name]='unavailable'
        continue
    assert sha(p)==expected
    with zipfile.ZipFile(p) as z:
        files=[x for x in z.infolist() if not x.is_dir()]
        images=[x for x in files if Path(x.filename).suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
        keys=[]
        for x in images:
            with z.open(x) as f:
                keys.append(hashlib.file_digest(f,'sha256').hexdigest())
        result[name]=dict(sha256=expected,extensions=dict(Counter(Path(x.filename).suffix for x in files)),images=len(keys),distinct=len(set(keys)),exact_matches=len(set(keys)&original))
    if name=='BDFD9_v3.zip' and p.exists():
        with zipfile.ZipFile(p) as z:
            meta=list(csv.DictReader(z.read('BDFD9_v3/dataset_metadata.csv').decode('utf8').splitlines()))
            assert len(meta)==len(images)
            holes=[]
            counts=Counter()
            for r in meta:
                label='BDFD9_v3/'+r['split']+'/labels/'+Path(r['filename']).stem+'.txt'
                boxes=z.read(label).decode().splitlines()
                assert len(boxes)==int(r['n_instances'])
                present=False
                for b in boxes:
                    c,x,y,w,h=b.split()
                    assert 0<=int(c)<9 and all(0<=float(t)<=1 for t in (x,y,w,h)) and min(float(w),float(h))>0
                    counts[c]+=1
                    present |= c=='1'
                if present:
                    holes.append(r)
            result[name].update(metadata_polygon_rows=sum(int(x["n_polygons"])>0 for x in meta),boxes=sum(counts.values()),hole_boxes=counts['1'],hole_images=len(holes),hole_groups=len({x['group_id'] for x in holes}),hole_factories=dict(Counter(x['factory_id'] for x in holes)),hole_splits=dict(Counter(x['split'] for x in holes)))

print(result)
(D/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


