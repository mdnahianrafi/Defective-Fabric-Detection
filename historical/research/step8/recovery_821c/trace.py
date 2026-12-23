"""Resolve provenance of all hold edges without opening held reference images."""
from pathlib import Path
import sys,hashlib,json,csv
from collections import Counter,defaultdict
import numpy as np
D=Path(__file__).resolve().parent
S=D.parent
B=S/'islam_821b'
sys.path[:0]=[str(S),str(S/'split_821')]
from screen import R,rows,base,inv,ref,save
from similarity import orientations
assert __debug__
keys={r['group']:r for r in rows(B/'blind_key.csv')}
files={r['path']:r for r in rows(B/'files.csv')}
features={r['path']:r for r in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
held={r['group'] for r in inv.values() if r['status'] in ('protected','paired reserve')}
assert not keys.keys()&held
targets=[p for p,i in inv.items() if i['group'] in held]
hashes=np.array([int(features[p]['phash'],16) for p in targets],dtype=np.uint64)
matches=[]
variants=[]
for p,f in files.items():
    g=f['group']
    if g not in keys:continue
    assert inv[p]['status']=='similarity hold' and p not in ref['fit_and_tuning_exclusions']['local_paths']
    assert hashlib.sha256((base/p).read_bytes()).hexdigest()==f['sha256']==features[p]['sha256']
    v=np.array(orientations(base/p),dtype=np.uint64)
    assert int(v[0])==int(features[p]['phash'],16)
    dist=np.bitwise_count(v[:,None]^hashes)
    row=dict(case=keys[g]['case'],group=g,path=p,rep=int(keys[g]['path']==p),aug=int(f['marked_augmentation']),minimum=int(dist.min()),hits=int((dist.min(axis=0)<=12).sum()))
    variants.append(row)
    for j in np.flatnonzero(dist.min(axis=0)<=12):
        q=targets[j]
        t=int(dist[:,j].argmin())
        matches.append(dict(**row,target=inv[q]['group'],role=inv[q]['status'],target_sha=inv[q]['sha256'],distance=int(dist[t,j]),turns=t%4,flip=t//4,exact=features[p]['pixel_sha256']==features[q]['pixel_sha256']))
save(D/'variants.csv',variants)
save(D/'hits.csv',matches)
expected={}
for e in rows(S/'scale_820/similarity.csv'):
    for g,h in ((e['left'],e['right']),(e['right'],e['left'])):
        if g in keys and h in held:expected[g,h]=int(e['distance'])
actual={}
for r in matches:
    k=r['group'],r['target']
    actual[k]=min(actual.get(k,64),r['distance'])
assert expected==actual
print(len(variants),len(matches),len(actual),Counter(r['exact'] for r in matches))
print(Counter((r['aug'],r['role'],r['distance']) for r in matches))
print(Counter(('aug' if r['aug'] else 'unmarked',bool(r['hits'])) for r in variants))
for g,k in keys.items():
    a=[r for r in matches if r['group']==g]
    b=[r for r in variants if r['group']==g]
    print(k['case'],len(b),min([x['distance'] for x in a],default=None),sum(r['hits'] for r in b if not r['aug']),[r['minimum'] for r in b if r['rep']][0])
