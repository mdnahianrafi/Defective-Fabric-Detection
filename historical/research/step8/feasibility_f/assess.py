"""Hypothetical group allocations. No images copied or models fit."""
from groups import active, classes, group, save
from collections import Counter
from hashlib import sha256


seed=20261213
def tie(s):
    return sha256(f'{seed}/{s}'.encode()).digest()

summary=[]
folds=[]
membership=[]
for mode in ('direct','bridges','full'):
    components,veto=group(mode)
    units={g:v for g,v in components.items() if g not in veto}
    assert all(len({active[k]['label'] for k in v})==1 for v in units.values())
    labels={g:active[v[0]]['label'] for g,v in units.items()}
    for n in (2,3,4,5):
        parts=[[] for _ in range(n)]
        def size(i,c=None):
            return sum(len(units[g]) for g in parts[i] if c is None or labels[g]==c)
        for c in sorted(classes,key=lambda c:(sum(v==c for v in labels.values()),c)):
            candidates=sorted((g for g in units if labels[g]==c),key=lambda g:(-len(units[g]),tie(g)))
            for g in candidates:
                i=min(range(n),key=lambda j:(size(j,c),size(j),tie(f'{g}/{j}')))
                parts[i].append(g)
        assert Counter(g for p in parts for g in p)==Counter(units.keys())
        counts=Counter(labels.values())
        missing=[c for c in classes if counts[c]<n]
        for c in classes:
            sizes=[size(j,c) for j in range(n)]
            assert (min(sizes)>0)==(counts[c]>=n)
            summary.append(dict(mode=mode,folds=n,label=c,groups=counts[c],images=sum(sizes),
                                smallest_assessment=min(sizes),largest_assessment=max(sizes),
                                smallest_fit=sum(sizes)-max(sizes),all_classes_covered=not missing))
        if missing:
            continue
        for j,part in enumerate(parts):
            test={k for g in part for k in units[g]}
            fit={k for g in units if g not in part for k in units[g]}
            assert not fit&test
            for field in ('group','path'):
                assert {active[k][field] for k in fit}.isdisjoint(active[k][field] for k in test)
            folds.append(dict(mode=mode,folds=n,fold=j+1,fit=len(fit),assessment=len(test),
                              **{c:size(j,c) for c in classes}))
            for g in part:
                membership.append(dict(mode=mode,folds=n,assessment_fold=j+1,unit=g,cases=' '.join(units[g]),authorized_for_fit='no'))
save('coverage.csv',summary)
save('fold_counts.csv',folds)
save('illustrations.csv',membership)
print(len(summary),'class scenarios checked',len(folds),'folds with all classes')
