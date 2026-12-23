"""Independent checks on the saved lists. No model imports."""
from screen import *
from collections import Counter
photo=read(HERE/'photo_decisions.csv')
assert len(photo)==len({r['case'] for r in photo})==652
assert {r['case'] for r in photo if r['original_warning']=='True'}==set(cases)
assert {r['case'] for r in photo if r['original_warning']=='False'}.isdisjoint(cases)
assert all(r['training_release']=='0' for r in photo)
assert len(read(HERE/'links.csv'))==len(pairs)
assert sum(int(r['files']) for r in read(HERE/'priority.csv'))==275
denied={x['case'] for x in photo if x['decision']!='retain provisionally'}
assert len(denied)==427
guardhash={r['sha256'] for r in disputes+lock['items']+read(S/'negatives_821l/liu_controls.csv')}
guardhash.update(excluded)
unavailable=[r for r in audit if r['split']!='train' or r['case'] in denied]
source={r['case']:r for r in audit}
cohorts={}
for arm,texture in [('baseline','lattice'),('diverse','printed')]:
    draft=read(HERE/(arm+'_draft.csv'))
    keys={r['case'] for r in draft}
    assert len(draft)==len(keys)==591
    assert keys=={r['case'] for r in audit if r['split']=='train' and r['role'] in ('shared',arm+'_only')}-denied
    assert len({r['sha256'] for r in draft})==591
    assert len({r['group'] for r in draft})==347
    assert not {r['group'] for r in draft}&(bad|{r['group'] for r in unavailable})
    assert not {r['sha256'] for r in draft}&guardhash
    for r in draft:
        assert r['training_release']=='0'
        assert all(r[k]==v for k,v in source[r['case']].items())
        if r['role']!='shared':
            assert r['texture']==texture and r['source']=='Liu' and r['target']=='background'
    assert sum(len(json.loads(r['boxes'])) for r in draft)==738
    assert sum(r['target']=='background' for r in draft)==73
    assert len(keys&set(cases))==225
    cohorts[arm]=keys
a,b=cohorts.values()
assert len(a&b)==576 and len(a-b)==len(b-a)==15
assert len(read(J/'runs.csv'))==18 and all(r['status']=='BLOCKED' for r in read(J/'runs.csv'))
print('Verified two blocked drafts. 576 common and 15 condition-specific. No disputed or guarded IDs.')
paths=[HERE.parent/'audit.csv',J/'dispute_hold.csv',lockpath]+sorted(HERE.glob('*.csv'))+sorted(HERE.glob('*.py'))
(HERE/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(R).as_posix()+'\n' for p in paths))

