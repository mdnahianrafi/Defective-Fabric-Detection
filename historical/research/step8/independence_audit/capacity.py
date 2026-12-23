"""Count common detector inputs and plan paired tests. No models loaded."""
from pathlib import Path
import csv, json, hashlib, zipfile, io
from collections import Counter
from PIL import Image
import numpy as np
from scipy.stats import binom
D=Path(__file__).resolve().parent
S=D.parent
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def hashes(rows): return {r['sha256'] for r in rows}
def save(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
files=read(S.parent/'step2/provisional_groups.csv')
strips=read(D/'staged.csv')
allhash=hashes(files)|{r['hash'] for r in strips}
assert (len(files),len(hashes(files)),len(strips),len(allhash))==(5928,5921,140,6061)
M=S/'reconciliation_821m'
disputed=read(M/'sample_comparison.csv')
units={r['unit'] for r in disputed}
flags=hashes(read(S/'audit_821r/review.csv'))
controls=hashes(read(S/'negatives_821l/liu_controls.csv'))
ex=json.loads((S.parent/'step7/evaluation_lock/manifest_v2.json').read_bytes())['fit_and_tuning_exclusions']
with zipfile.ZipFile(S/'experiment_b_split/Fabric_Experiment_B.zip') as z:
    train,held=[list(csv.DictReader(io.StringIO(z.read('fold_full_'+k+'.csv').decode()))) for k in ['train','held']]
    labels=json.loads(z.read('classes.json'))
    assert len(hashes(train))==len(train)==1143 and hashes(train)<=allhash
    assert not hashes(train)&(hashes(held)|controls|set(ex['exact_image_sha256']))
    assert hashes(disputed)<=flags<=hashes(train)
    for r in train:
        h=r['sha256']
        assert r['group'] not in ex['groups'] and r['path'] not in ex['local_paths']
        raw=z.read('pool/'+r['case']+'.jpg')
        assert hashlib.sha256(raw).hexdigest()==h
        with Image.open(io.BytesIO(raw)) as im:
            w,height=im.size
            assert (w,height)==(int(r['width']),int(r['height']))
            im.verify()
        boxes=json.loads(r['xyxy'])
        assert (not boxes and r['target']=='background') or (boxes and r['target'] in labels)
        assert all(0<=x<X<=w and 0<=y<Y<=height for x,y,X,Y in boxes)
        r['boxes']=len(boxes)
        r['status']='Liu treatment' if r['source']=='Liu' else 'disputed' if h in hashes(disputed) else 'disputed unit sibling' if r['unit'] in units else 'other provisional' if h in flags else r['evidence']
assert hashes(read(M/'fold_full_train.csv'))==hashes(r for r in train if r['source']!='Liu')
save('training_review.csv',[{k:r[k] for k in ('case','sha256','source','unit','target','boxes','soft_hold','status')} for r in train])
print(Counter(r['status'] for r in train))
summary=[]
for name,eligible in [('reviewed without warnings',{'reviewed'}),('reviewed',{'reviewed'}),('exclude provisional',{'reviewed','archive'}),('exclude disputed units',{'reviewed','archive','other provisional'}),('exclude disputed images',{'reviewed','archive','other provisional','disputed unit sibling'})]:
    rows=[r for r in train if r['status'] in eligible and ('without' not in name or r['soft_hold']=='0')]
    counts=Counter(r['target'] for r in rows)
    summary.append(dict(rule=name,base=len(rows),positive=len(rows)-counts['background'],clean=counts['background'],plus_liu=len(rows)+32,units=len({r['unit'] for r in rows}),warnings=sum(int(r['soft_hold']) for r in rows),boxes=sum(r['boxes'] for r in rows),**{k:counts[k] for k in labels}))
    print(list(summary[-1].values()))
save('training_counts.csv',summary)
# Exact conditional two-sided paired McNemar power averaged over random discordant counts.
def plan(q,delta,alpha):
    d=np.arange(2501)
    k=binom.ppf(alpha/2,d,.5).astype(int)
    k-=binom.cdf(k,d,.5)>alpha/2
    p=(1+delta/q)/2
    conditional=binom.cdf(k,d,p)+binom.sf(d-k-1,d,p)
    for n in range(25,2501,25):
        power=binom.pmf(d[:n+1],n,q)@conditional[:n+1]
        if power>=.9: return dict(discordance=q,difference=delta,alpha=alpha,usable=n,power=round(float(power),5),collect=int(np.ceil(n/.9)))
    raise ValueError
plans=[plan(q,delta,alpha) for alpha in [.05,.05/3,.05/6] for q,delta in [(.10,.05),(.15,.05),(.20,.05),(.20,.10)]]
save('paired_power.csv',plans)
print([(r['usable'],r['collect']) for r in plans])

