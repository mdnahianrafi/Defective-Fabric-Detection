"""Photo-level historical diagnostics and supplemental ranked stain AP."""
import math
from scipy.stats import binomtest

def ratio(n,d):
    return n/d if d else None

def rate(n,d):
    return dict(count=n,total=d,value=ratio(n,d),
                exact95=list(binomtest(n,d).proportion_ci(method='exact')) if d else None)

def iou(a,b):
    def area(x):
        return max(0,x[2]-x[0])*max(0,x[3]-x[1])
    common=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return common/(area(a)+area(b)-common)

def hits(r,boxes,t=.5):
    available=dict(enumerate(r['boxes']))
    for b in boxes:
        v,k=max(((iou(b['xyxy'],g),k) for k,g in available.items()),default=(0,None))
        if v>=t:
            del available[k]
        yield int(v>=t)

def validate(rows,pred,names):
    if set(pred)!={r['case'] for r in rows} or len(pred)!=len(rows):
        raise ValueError('Incomplete or duplicated image coverage')
    for r in rows:
        boxes=pred[r['case']]
        if not isinstance(boxes,list) or len(boxes)>100:
            raise ValueError(r['case'])
        for b in boxes:
            x,y,u,v=b['xyxy']
            if not (b['label'] in names and .001<=b['score']<=1 and
                    0<=x<u<=r['width'] and 0<=y<v<=r['height']):
                raise ValueError((r['case'],b))
        boxes.sort(key=lambda b:-b['score'])

def maximum(boxes):
    return max((b['score'] for b in boxes),default=0.)

def cutoff(cal,pred):
    values=sorted((maximum(pred[r['case']]) for r in cal if r['boxes']),reverse=True)
    t=values[math.ceil(.90*len(values))-1]
    return t or None

def score(rows,pred,t):
    photos=[]
    count=typed=found=refs=0
    for r in rows:
        raw=pred[r['case']]
        boxes=[b for b in raw if b['score']>=t]
        n=sum(hits(r,boxes))
        m=sum(hits(r,[b for b in boxes if b['label']=='visible_stain']))
        count+=len(boxes)
        refs+=len(r['boxes'])
        typed+=m
        found+=n
        photos.append(dict(case=r['case'],actual=bool(r['boxes']),defective=bool(boxes),
                           maximum=maximum(raw) or None,matches=n,stain_matches=m))
    tp,fn,fp,tn=[sum(p['actual']==a and p['defective']==b for p in photos)
                 for a,b in [(1,1),(1,0),(0,1),(0,0)]]
    d,c=tp+fn,tn+fp
    def box(k,n):
        return dict(matches=k,predictions=n,references=refs,precision=ratio(k,n),
                    recall=ratio(k,refs),f1=ratio(2*k,n+refs))
    typed_n=sum(b['label']=='visible_stain' and b['score']>=t for r in rows for b in pred[r['case']])
    return dict(threshold=t,TP=tp,TN=tn,FP=fp,FN=fn,accuracy=rate(tp+tn,d+c),
                balanced_accuracy=(tp/d+tn/c)/2,defect_precision=rate(tp,tp+fp),
                clean_precision=rate(tn,tn+fn),specificity=rate(tn,c),false_alarm=rate(fp,c),
                recall=rate(tp,d),miss=rate(fn,d),defect_f1=ratio(2*tp,2*tp+fp+fn),
                clean_f1=ratio(2*tn,2*tn+fp+fn),localized=rate(sum(p['matches']>0 for p in photos),d),
                stain_localized=rate(sum(p['stain_matches']>0 for p in photos),d),
                localization_boxes=box(found,count),stain_boxes=box(typed,typed_n),photos=photos)

def class_ap(rows,pred,category):
    # Equal scores use manifest order, then native detection order.
    total=sum(len(r['boxes']) for r in rows)
    aps=[]
    for i in range(50,96,5):
        ranked=[]
        for r in rows:
            boxes=[b for b in pred[r['case']] if b['label']==category]
            ranked.extend(zip([b['score'] for b in boxes],hits(r,boxes,i/100)))
        tp=0
        pr=[]
        for k,(s,h) in enumerate(sorted(ranked,key=lambda x:-x[0]),1):
            tp+=h
            pr.append((s,tp/total,tp/k))
        if i==50:
            curve=pr
        aps.append(sum(max((p for _,r,p in pr if r>=j/100),default=0) for j in range(101))/101)
    return aps[0],sum(aps)/10,curve

def supplement(rows,pred):
    ap50,mean,curve=class_ap(rows,pred,'visible_stain')
    return dict(stain_AP50=ap50,stain_AP50_95=mean,PR50_score_recall_precision=curve)

def evaluate(rows,pred,names):
    validate(rows,pred,names)
    cal,panel,stress=([r for r in rows if r['split']==s] for s in ('cal','panel','stress'))
    a,b=([maximum(pred[r['case']]) for r in panel if bool(r['boxes'])==y] for y in (True,False))
    auc=sum((x>y)+.5*(x==y) for x in a for y in b)/(len(a)*len(b))
    op=cutoff(cal,pred)
    result=dict(auroc=auc,supplement=supplement(panel,pred),calibrated_cutoff=op,
                calibration=score(cal,pred,op) if op else None,points={})
    for key,t in [('0.10',.1),('0.20',.2),('0.25',.25),('0.30',.3),('0.40',.4),('0.50',.5),('validation',op)]:
        if t is None:
            continue
        point=score(panel,pred,t)
        point['liu']={}
        for kind in ['printed','lattice']:
            group=[r for r in stress if r['texture']==kind]
            alarms=[r['case'] for r in group if maximum(pred[r['case']])>=t]
            point['liu'][kind]=dict(rate=rate(len(alarms),len(group)),cases=alarms)
        result['points'][key]=point
    return result
