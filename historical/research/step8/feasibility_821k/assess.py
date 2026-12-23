from inputs import *
import math,zipfile,io
from itertools import product
# These are metadata baselines. No image pixels or benchmark predictions.
def counts(data):
 c=defaultdict(lambda:[0,0])
 for t in data:c[t['source']][int(t['target']=='background')]+=1
 return dict(c)
def ratio(n,d):return round(n/d,6) if d else None
scores=[]
def baseline(title,fit,score):
 assert score.keys()<=fit.keys()
 for name in ['always defect','source majority']:
    tp=fn=tn=fp=0
    for source,(p,n) in score.items():
        if name=='always defect' or fit[source][0]>=fit[source][1]:tp+=p;fp+=n
        else:fn+=p;tn+=n
    total=tp+tn+fp+fn
    scores.append(dict(scenario=title,rule=name,n=total,TP=tp,FN=fn,TN=tn,FP=fp,accuracy=ratio(tp+tn,total),
        sensitivity=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),balanced_accuracy=round((tp/(tp+fn)+tn/(tn+fp))/2,6) if tp+fn and tn+fp else None))
orig={'Islam':[2468,0],'Liu':[0,2896],'Pathirana':[390,68],'AITEX':[106,0]}
baseline('Earlier table label illustration',orig,orig)
tr=counts(train)
assert tr=={'Islam':[923,0],'Pathirana':[153,38]}
baseline('8.21J candidate training prevalence',tr,tr)
baseline('8.21J held Pathirana only',tr,counts(held))
OOF=[]
for i in (1,2,3):
 a=read(J/f'fold_{i}_train.csv')
 b=read(J/f'fold_{i}_held.csv')
 for k in ('component','unit','group','sha256'):assert not {r[k] for r in a}&{r[k] for r in b}
 assert all(p>n for p,n in counts(a).values())
 OOF.extend(b)
assert len(OOF)==len({t['sha256'] for t in OOF})==205
baseline('8.21J pooled held folds',tr,counts(OOF))
dims=defaultdict(set)
for t in train:dims[(t['width'],t['height'])].add(t['source'])
assert all(len(v)==1 for v in dims.values())
assert all(t['source'] in dims[t['width'],t['height']] for t in OOF+held)
print('raw size predicts source',len(OOF+held))
liu=read(D/'liu.csv')
l=sum(t['status']=='reviewed' for t in liu)
assert l==199
proposal=dict(tr,Liu=[0,l],AITEX=[38,72])
for s,c in [('Add 199 reviewed Liu only',dict(tr,Liu=[0,l])),('Four-source counterfactual',proposal)]:
 baseline(s,c,c)
# Best possible hard source-only rule on training counts under equal class weights.
def best_bal(c):
 p=sum(x[0] for x in c.values());n=sum(x[1] for x in c.values())
 return {k:[int(x/p>=y/n),int(x/p<y/n)] for k,(x,y) in c.items()}
for s,c in [('8.21J',tr),('Four-source counterfactual',proposal)]:
 baseline(s+' balanced source ceiling',best_bal(c),c)
 scores.pop(-2)
 scores[-1]['rule']='best source-only balanced accuracy'
save('source_rules.csv',scores)
for t in scores:
 if t['rule']!='always defect':print(t['scenario'],t['accuracy'],t['balanced_accuracy'],t['specificity'])
# One possible crop per positive Islam photo. Require a 32px buffer on every side of every reference.
crops=[]
for t in train:
 if t['source']!='Islam':continue
 boxes=json.loads(t['xyxy'])
 assert boxes and int(t['width'])==int(t['height'])==640
 def distance(x,y):
    return min(max(x-u,y-v,l-x-320,b-y-320) for l,b,u,v in boxes)
 gap,x,y=max((distance(x,y),x,y) for x,y in product(range(0,321,32),repeat=2))
 if gap>=32:
    crops.append(dict(case=t['case'],sha256=t['sha256'],unit=t['unit'],component=t['component'],target=t['target'],evidence=t['evidence'],soft_hold=t['soft_hold'],xyxy=json.dumps([x,y,x+320,y+320]),clearance=round(gap,3),status='unverified only'))
save('crop_screen.csv',crops)
print('possible crops',len(crops),len({t['unit'] for t in crops}),Counter(t['evidence'] for t in crops),len({t['unit'] for t in crops if t['evidence']=='reviewed'}))
# Source-specific controls without repeating any strip. Photos and strips remain separate tasks.
fabric=[]
for f in ['01','03','04','06']:
 opts=[t for t in read(D/'aitex.csv') if t['fabric']==f]
 p=sum(r['status']=='positive candidate' for r in opts)
 n=sum(r['status']=='matched source-clean' for r in opts)
 fabric.append(dict(fabric=f,positive=p,source_clean=n,balanced_pairs=min(p,n)))
save('fabric.csv',fabric)
print('balanced pairs',sum(t['balanced_pairs'] for t in fabric))
with zipfile.ZipFile(S/'extended_30/Step_8_8_20261214_112629.zip') as z:
 meta=json.loads(z.read('environment.json'))
 results=list(csv.DictReader(io.StringIO(z.read('stain30/results.csv').decode())))
assert len(results)==30 and 'T4' in meta['gpu']
sec=meta['seconds_training']/210
assert round(meta['seconds_training'],1)==float(read(S/'integration_813/runtime.csv')[0]['linear_seconds'])
schedule=[]
def budget(s,counts):
 batches=sum(math.ceil(n/4) for n in counts)*100
 schedule.append(dict(scenario=s,runs=len(counts),input_counts=' '.join(map(str,counts)),batches=batches,T4_linear_hours=round(sec*batches/3600,2),epoch_saves=len(counts)*100))
budget('8.21J full only',[1114])
budget('8.21J CV only',[1046,1048,1043])
budget('8.21J full plus CV',[1114,1046,1048,1043])
budget('AITEX tile branch only',[990])
# Illustrative generic foreground workload only, not a typed model schedule.
inputs={'Islam':923,'Pathirana':191,'Liu':199,'AITEX':990}
total=sum(inputs.values())
budget('Hypothetical all inputs',[total])
for k,n in inputs.items():budget('Hypothetical omit '+k,[total-n])
budget('Pooled plus four omissions',[total]+[total-n for n in inputs.values()])
save('runtime.csv',schedule)
print(schedule[0],schedule[-1])
