"""Calibrate previously specified screens on development-only scene judgments."""
import sys,json,hashlib,csv,io
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent
S=D.parent
G=S/'review_g'
sys.path[:0]=[str(G),str(S/'split_821'),str(S)]
from evaluate import judgments
from screen import rows,save,base,inv,ref
from similarity import orientations
assert __debug__
review=G/'step_8_6g_review.json'
assert hashlib.sha256(review.read_bytes()).hexdigest()==json.loads((G/'sensitivity.json').read_bytes())['review_sha256']
answers=judgments(json.loads(review.read_bytes()))
key={r['case']:r for r in rows(G/'key.csv')}
for k,f in [('Sew3','recovery_d/triage.csv'),('T063','recovery/candidates.csv')]:
    key[k]=next(r for r in rows(S/f) if r['case']==k)
decision,=rows(S/'recovery_d/reviewer_decision.csv')
assert decision['scene_judgment']=='different_scenes'
assert [key[k]['group'] for k in ('Sew3','T063')]==[decision['group_a'],decision['group_b']]
answers['Sew3','T063']='different'
groups={r['group'] for r in key.values()}
variants=defaultdict(list)
for p,r in inv.items():
    if r['group'] not in groups:continue
    assert r['status'] not in ('protected','paired reserve') and p not in ref['fit_and_tuning_exclusions']['local_paths']
    assert hashlib.sha256((base/p).read_bytes()).hexdigest()==r['sha256']
    variants[r['group']].append(p)
views={p:orientations(base/p) for paths in variants.values() for p in paths}
def dist(x,y):
    return min((u^v[0]).bit_count() for h,t in [(x,y),(y,x)] for u in h for v in [t])
cv2.setNumThreads(2)
cv2.setRNGSeed(821)
sift=cv2.SIFT_create(nfeatures=300,contrastThreshold=.006)
bf=cv2.BFMatcher()
def feat(im):
    pts,desc=sift.detectAndCompute(cv2.createCLAHE(2.0).apply(im),None)
    assert len(pts)>=4
    return np.float32([p.pt for p in pts]),desc
def geom(first,second):
    x,u=first
    y,v=second
    good={m.trainIdx:m.queryIdx for m,n in bf.knnMatch(u,v,k=2) if m.distance<.75*n.distance}
    if len(good)<4:return 0
    mat,mask=cv2.estimateAffinePartial2D(x[list(good.values())],y[list(good)],ransacReprojThreshold=4)
    return int(mask.sum()) if mat is not None else 0
feats={}
controls=[]
for k,r in key.items():
    p=r['path']
    assert p in variants[r['group']]
    if 'sha256' in r:assert r['sha256']==inv[p]['sha256']
    im=cv2.imread(str(base/p),0)
    feats[k]=feat(im)
    h,w=im.shape
    for name,x in [('identity',im),('rotate90',np.rot90(im)),('flip',im[:,::-1]),('center80',cv2.resize(im[h//10:h-h//10,w//10:w-w//10],(w,h)))]:
        stream=io.BytesIO()
        Image.fromarray(x).save(stream,format='PNG')
        stream.seek(0)
        controls.append(dict(case=k,transform=name,distance=dist(views[p],orientations(stream)),points=geom(feats[k],feat(x))))
save(D/'controls.csv',controls)
edges=rows(S/'scale_820/similarity.csv')
def components(limit):
    parent={}
    def root(x):
        while x in parent:x=parent[x]
        return x
    for e in edges:
        if int(e['distance'])<=limit:
            a,b=root(e['left']),root(e['right'])
            if a!=b:parent[a]=b
    return {g:root(g) for g in groups}
comp={t:components(t) for t in [8,10,12]}
pairs=[]
for (a,b),truth in answers.items():
    x,y=key[a],key[b]
    g,h=x['group'],y['group']
    groupdist=min(dist(views[p],views[q]) for p in variants[g] for q in variants[h])
    pairs.append(dict(a=a,b=b,panel=x.get('panel','D'),truth=truth,distance=dist(views[x['path']],views[y['path']]),family=groupdist,points=geom(feats[a],feats[b]),**{f'graph{t}':m[g]==m[h] for t,m in comp.items()}))
save(D/'human_pairs.csv',pairs)
print(len(views),Counter(p['truth'] for p in pairs))
summary=[]
for name,data in [('human',pairs)]+[(n,[r for r in controls if r['transform']==n]) for n in ['identity','rotate90','flip','center80']]:
    rules={f'photo{t}':lambda r,t=t:r['distance']<=t for t in comp}
    rules['geometry']=lambda r:r['points']>=6
    if name=='human':
        rules.update({f'family{t}':lambda r,t=t:r['family']<=t for t in comp})
        rules.update({f'graph{t}':lambda r,t=t:r[f'graph{t}'] for t in comp})
        rules['either']=lambda r:r['family']<=12 or r['points']>=6
    for rule,test in rules.items():
        c=Counter((r.get('truth','same'),bool(test(r))) for r in data)
        summary.append(dict(set=name,rule=rule,detected=c['same',True],missed=c['same',False],false_flags=c['different',True],cleared=c['different',False]))
save(D/'summary.csv',summary)
