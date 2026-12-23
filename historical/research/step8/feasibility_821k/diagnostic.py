from inputs import *
import math
def ratio(n,d):return n/d if d else None
def evaluate(name,source,rows,predict):
    p=[r for r in rows if r['target']!='background']
    n=[r for r in rows if r['target']=='background']
    tp=sum(predict(r) for r in p);tn=sum(not predict(r) for r in n)
    return dict(rule=name,source=source,photos=len(rows),positive=len(p),negative=len(n),TP=tp,TN=tn,FP=len(n)-tn,FN=len(p)-tp,accuracy=ratio(tp+tn,len(rows)),recall=ratio(tp,len(p)),specificity=ratio(tn,len(n)),balanced_accuracy=(tp/len(p)+tn/len(n))/2 if n and p else None)
def fit(rows):
    counts=Counter((r['source'],r['target']=='background') for r in rows)
    sources={r['source'] for r in rows}
    dims={(r['width'],r['height']):r['source'] for r in rows}
    assert all(dims[r['width'],r['height']]==r['source'] for r in rows)
    pos=sum(r['target']!='background' for r in rows)
    neg=len(rows)-pos
    assert pos and neg
    return dims,{s:counts[s,False]*neg>=counts[s,True]*pos for s in sources}
def compare(data,alarms=None):
    results=[]
    for rule,fn in [('always positive',lambda t:True),('dimension rule',lambda t:t['dimension_alarm'])]:
        for src in ['pooled']+sorted({t['source'] for t in data}):
            results.append(evaluate(rule,src,[t for t in data if src in ('pooled',t['source'])],fn))
    if alarms is not None:
        assert set(alarms)=={r['case'] for r in data}
        for src in ['pooled']+sorted({t['source'] for t in data}):
            results.append(evaluate('trained detector',src,[t for t in data if src in ('pooled',t['source'])],lambda t:alarms[t['case']]))
    return results
def apply(fitrows,heldrows,fold):
    d,m=fit(fitrows)
    out=[]
    for t in heldrows:
        src=d[(t['width'],t['height'])]
        assert src==t['source']
        out.append(dict(case=t['case'],fold=fold,source=src,target=t['target'],dimension_alarm=m[src]))
    return out
def run():
    data=[]
    for i in (1,2,3):data.extend(apply(read(J/f'fold_{i}_train.csv'),read(J/f'fold_{i}_held.csv'),i))
    full=apply(train,held,'full')
    assert len({r['case'] for r in data+full})==244
    save('metadata_predictions.csv',data+full)
    for label,rows in [('cv',data),('full',full)]:
        result=compare(rows)
        for r in result:print(label,r['rule'],r['source'],r['TP'],r['TN'],r['balanced_accuracy'])
        save(label+'_diagnostics.csv',result)
    return data,full
if __name__=='__main__':run()
