"""Study 3 identity screening only. No fitting or model scores."""
import sys, re, datetime as dt
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'scene_check'))
from links import J, G, bad, excluded, inv, read, PHOTOS, R, S, nx, Counter, defaultdict, json, csv, hashlib
sys.path.insert(0,str(S))
from similarity import orientations
import numpy as np
from PIL import Image, ImageOps
from itertools import product

def save(file,rows):
    with (HERE/file).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def stem(r):
    return Path(r['path']).name.split('.rf.')[0].split('_augmented')[0]

def timestamp(r):
    match=re.search(r'(20\d{6})[_-](\d{6})',stem(r))
    if match:
        return dt.datetime.strptime(''.join(match.groups()),'%Y%m%d%H%M%S')

lockpath=R/'step7/evaluation_lock/manifest_v2.json'
assert hashlib.sha256(lockpath.read_bytes()).hexdigest()==lockpath.with_suffix('.sha256').read_text().split()[0]
lock=json.loads(lockpath.read_bytes())
disputes=read(J/'dispute_hold.csv')
assert Counter(x['status'] for x in disputes)=={'disputed':30,'disputed unit sibling':122}
protected=set(lock['fit_and_tuning_exclusions']['groups'])
disputed={x['group'] for x in inv if x['sha256'] in {r['sha256'] for r in disputes}}
audit=read(HERE.parent/'audit.csv')
byhash={r['sha256']:r for r in inv}
cases={r['case']:{**r,'path':byhash[r['sha256']]['path']} for r in audit if r['direct_warning']=='True'}
assert len(cases)==551 and all(r['group'] not in bad and r['sha256'] not in excluded and r['role']=='shared' and r['split']=='train' for r in cases.values())
guards={f'G{i:04}':r for i,r in enumerate(inv) if r['group'] in bad}
data=cases|guards
groups=defaultdict(list)
for k,r in data.items():
    groups[r['group']].append(k)
pairs=sorted({(r['group'],g) for r in cases.values() for g in set(G[r['group']])&bad})
assert len(pairs)==534
if __name__=='__main__':
    features={x['path']:x for x in map(json.loads,(R/'step2/image_features.jsonl').read_text(encoding='utf8').splitlines())}
    assert not {features[r['path']]['pixel_sha256'] for r in cases.values()} & {features[r['path']]['pixel_sha256'] for r in guards.values()}
    for r in data.values():
        assert r['sha256']==features[r['path']]['sha256']==hashlib.sha256((PHOTOS/r['path']).read_bytes()).hexdigest()
    save('index.csv',[dict(id=k,group=r['group'],source=r['source'],sha256=r['sha256'],stem=stem(r),guard=int(k in guards)) for k,r in data.items()])
    ref=np.array([int(features[r['path']]['phash'],16) for r in guards.values()],dtype=np.uint64)
    pop=np.array([n.bit_count() for n in range(256)],dtype=np.uint8)
    out=[]
    for a,r in cases.items():
        codes=np.array(orientations(PHOTOS/r['path']),dtype=np.uint64)
        assert codes[0]==int(features[r['path']]['phash'],16)
        distances=pop[(codes[:,None]^ref).view(np.uint8).reshape(8,-1,8)].sum(axis=2)
        time=timestamp(r)
        links=set(G[r['group']])&bad
        for i,(b,h) in enumerate(guards.items()):
            j=int(distances[:,i].argmin())
            d=int(distances[j,i])
            gap=abs(int((time-timestamp(h)).total_seconds())) if time and timestamp(h) else None
            linked=h['group'] in links
            if linked or d<=12 or (gap is not None and gap<=60):
                out.append(dict(case=a,guard=b,left=r['group'],right=h['group'],linked=int(linked),distance=d,orientation=j,seconds=gap))
    save('screen.csv',out)
    print(len(out),Counter((x['linked'],x['distance']<=12) for x in out))
    print('group evidence',len(set((x['left'],x['right']) for x in out if x['distance']<=12)),len(set(x['case'] for x in out if x['distance']<=12)))
    print('timestamp',sum(timestamp(r)!=None for r in cases.values()),sum(timestamp(r)!=None for r in guards.values()))
    print('close',Counter(x['seconds'] for x in out if x['seconds'] is not None and x['seconds']<=10))
    print('stems',list(dict.fromkeys(stem(r) for r in cases.values() if not timestamp(r)))[:15])
