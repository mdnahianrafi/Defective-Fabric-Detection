"""Recount fixed-threshold image alarms from the earlier Step 8.19 single-class pilot."""
from inputs import *
root=S/'matched_818/analysis_819'
cases=read(root/'cases.csv')
out=[]
for t in read(root/'summary.csv'):
    name=t['seed']+'_'+t['arm']
    rows=[r for r in cases if r['run']==name]
    assert len(rows)==len({r['id'] for r in rows})==28
    pos=[r for r in rows if int(r['refs'])>0]
    neg=[r for r in rows if int(r['refs'])==0]
    assert len(pos)==10 and len(neg)==18
    def alarm(r):return float(r['top_valid_score'] or 0)>=.25
    tp=sum(map(alarm,pos));fp=sum(map(alarm,neg))
    loc=sum(int(r['hits'])>0 for r in pos)
    assert fp==int(t['alarms']) and loc==int(t['localized'])
    out.append(dict(run=name,TP=tp,FN=10-tp,TN=18-fp,FP=fp,accuracy=(tp+18-fp)/28,balanced_accuracy=(tp/10+(18-fp)/18)/2,positive_photos_localized=loc))
save('earlier_pilot.csv',out)
