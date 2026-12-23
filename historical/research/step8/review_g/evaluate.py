"""Read a completed review. Recompute bridge sensitivity only, never fit or release."""
from build import D,F,rows,read,sha,sets
from itertools import combinations
from collections import Counter,defaultdict
import sys,json

def judgments(data):
    key=rows(D/'key.csv')
    assert data['step']=='8.6G' and len(data['sets'])==len(sets)
    answers={}
    for i,(s,ids) in enumerate(zip(data['sets'],sets),1):
        ref=[x for x in key if int(x['panel'])==i]
        assert len(s['answers'])==len(ref) and {x['case'] for x in ref}==set(ids.split())
        assert isinstance(s['notes'],str)
        allowed={'Only this photo','Unsure'}|{f'Group {j+1}' for j in range(len(ref)//2)}
        counts=Counter(x['choice'] for x in s['answers'])
        if set(counts)-allowed or any(v<2 for k,v in counts.items() if k.startswith('Group ')):
            raise ValueError(f'Incomplete or invalid set {i}')
        for r,a in zip(ref,s['answers']):
            assert r['id']==a['id'] and r['sha256']==a['sha256']
        for j,k in combinations(range(len(ref)),2):
            u,v=[s['answers'][n]['choice'] for n in (j,k)]
            pair=tuple(sorted([ref[j]['case'],ref[k]['case']]))
            answers[pair]='unsure' if 'Unsure' in (u,v) else 'same' if u==v and u.startswith('Group ') else 'different'
    return answers

def simulate(answers):
    reps=rows(D.parent/'reconciliation/representatives.csv')
    parent={x['id']:x['id'] for x in reps}
    def find(k):
        while parent[k]!=k:
            k=parent[k]
        return k
    def join(a,b):
        i,j=sorted((find(a),find(b)))
        parent[j]=i
    prior=rows(D.parent/'recovery/units.csv')
    for row in prior:
        for k in row['members'].split():
            join(row['unit'],k)
    for x in rows(F/'pairs.csv'):
        if int(x['points'])>=8:
            join(x['a'],x['b'])
    conflicts=[p for p,v in answers.items() if v=='different' and find(p[0])==find(p[1])]
    for (a,b),v in answers.items():
        if v=='same':
            join(a,b)
    removed=[]
    for x in rows(F/'capture_flags.csv'):
        a,b=x['a'],x['b']
        if a not in parent or b not in parent:
            continue
        if answers.get(tuple(sorted((a,b))))=='different':
            removed.append([a,b])
        else:
            join(a,b)
    veto={find(k) for k in parent if k.startswith('H')}
    veto.update(find(x['unit']) for x in prior if x['reason']=='scene review')
    veto.update(find(k) for p in conflicts for k in p)
    active={x['case']:x['label'] for x in rows(D.parent/'reconciliation_c/updated_options.csv') if x['case'] in parent}
    assert len(active)==63
    kept={k:c for k,c in active.items() if find(k) not in veto}
    groups={c:len({find(k) for k,t in kept.items() if t==c}) for c in sorted(set(active.values()))}
    units=defaultdict(list)
    for k in sorted(kept):
        units[find(k)].append(k)
    return dict(units=sorted(units.values()),images=dict(Counter(kept.values())),groups=groups,fold_upper_bound=min(groups.values()),
                flagged=sorted(set(active)-set(kept)),conflicts=conflicts,omitted_filename_flags=removed,authorized_for_fit=False)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    before=simulate({})
    assert set(before['flagged'])=={x['case'] for x in rows(F/'review_paths.csv')}
    file=D/'step_8_6g_review.json'
    after=simulate(judgments(read(file)))
    (D/'sensitivity.json').write_text(json.dumps(dict(review_sha256=sha(file),before=before,after=after),indent=2),encoding='utf8')
