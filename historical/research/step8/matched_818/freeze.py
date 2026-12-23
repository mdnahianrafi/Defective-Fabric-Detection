"""Build a fixed development snapshot. Never overwrite changed files."""
from scenes import D,V,C,rows,sha,inputs
import json, zipfile, hashlib
assert __debug__
def write(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.read_bytes()==raw,path
    else:
        path.write_bytes(raw)
archive=C/'combined_816.zip'
assert sha(archive)=='69e34a67fbb24de59e77d80cc6afb17879225ffb78a26c420114db4babec1063'
assert sha(V/'step_8_17_review_v2.json')=='07cd81f8136c1de75f3970519e683d3c150f9d2dd7d0177730d5ae90db9f3a36'
assert sha(V/'proposed_pairs.csv')=='c356d105ea32a05099c1b45f3cdefa2ce513ba3edcf6b2483b5633595412ec75'
data=D/'data'
with zipfile.ZipFile(archive) as z:
    assert z.read('manifest.csv')==(C/'manifest.csv').read_bytes()
    for n in z.namelist():
        if n.startswith(('images/train/','labels/train/')) and not n.endswith('/'):
            write(data/n,z.read(n))
answers=json.loads((V/'step_8_17_review_v2.json').read_bytes())['answers']
audit=rows(V/'review_audit_v2.csv')
prior=rows(C/'manifest.csv')
paths=inputs()
assert len(answers)==len(audit)==len(paths)==28
assert len({r['unit'] for r in audit})==28
for a,r in zip(answers,audit):
    k=a['id']
    assert k==r['id'] and r['status']!='hold'
    assert sha(paths[k])==a['sha256']==r['sha256']
    assert all(r['unit']!=p['unit'] and r['sha256']!=p['sha256'] for p in prior)
    labels=[]
    for b in a['boxes']:
        x,y,X,Y=b['xyxy']
        w,h=a['width'],a['height']
        assert b['type']=='Stain' and 0<=x<X<=w and 0<=y<Y<=h
        labels.append(f'0 {(X+x)/(2*w)} {(Y+y)/(2*h)} {(X-x)/w} {(Y-y)/h}\n')
    write(data/f'images/val/{k}.jpg',paths[k].read_bytes())
    write(data/f'labels/val/{k}.txt',''.join(labels).encode())
write(data/'data.yaml',(C/'dataset/data.yaml').read_bytes())
write(D/'pairs.csv',(V/'proposed_pairs.csv').read_bytes())
write(D/'validation.json',json.dumps([dict(a,unit=r['unit']) for a,r in zip(answers,audit)],indent=2).encode())
files=[p for p in data.rglob('*') if p.is_file() and p.suffix!='.cache']
assert len(files)==183,len(files)
files.extend([D/'validation.json',D/'pairs.csv',D/'scene_pairs.csv'])
write(D/'lock.json',json.dumps({p.relative_to(D).as_posix():sha(p) for p in files},sort_keys=True,indent=2).encode())
print(sha(D/'lock.json'))
