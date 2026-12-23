"""Apply second-pass findings to both unreleased Study 3 rosters."""
from revisit import *
from collections import Counter
from itertools import chain
import csv

refined={
    'T066':('retain provisionally','Broad, regular parallel bands and a streak crossing them differ from the fine mesh of R013/R014 and the fine diagonal ribs around the hooked mark of G0333. All 165 targeted comparisons returned zero inliers.'),
    'U088':('retain provisionally','Coarse, irregular yarns and a dark curved mark with a separate dot differ from the fine ribs and single hooked mark of G0333. Keep with U091 as one recorded unit.'),
    'U089':('retain provisionally','Large ragged blot on coarse irregular weave differs from the fine regular guarded textiles. Nearby capture times are the sole remaining relationship cue.'),
    'U091':('retain provisionally','Coarse alternating yarn bands and the curved stain layout differ from the guarded ribs. Keep with U088 as one recorded unit.'),
    'T044':('elevated scene risk','Two- and three-second capture gaps to R007 and R008, plus intersecting folds and matching dark marks across the wrinkled textile. Sparse local alignment leaves exact identity unproven.')
}
recheck=read(HERE/'revisit_geometry.csv')
for code,(status,_) in refined.items():
    if status=='retain provisionally':
        assert max(int(x['inliers']) for x in recheck if x['code']==code)==0
prior={r['code']:r for r in priority}
counts=Counter(r['code'] for r in cases_in_review.values())
assert set(refined)<=set(prior)
assert all(int(row['files'])==counts[row['code']] for row in priority)
group_rows=[]
for page,group in enumerate(batched(sorted(priority,key=lambda r:(-int(r['files']),
        data[pick(r['group'])]['target']!='broken_button',r['code'])),8),1):
    for r in group:
        code=r['code']
        status,reason=refined.get(code,('hold unresolved',r['reason']))
        group_rows.append(dict(code=code,group=r['group'],files=counts[code],
             target=data[pick(r['group'])]['target'],disposition=status,reason=reason,
             comparisons=' '.join(description(k).split()[0] for k in manual[code]),sheet=f'revisit_{page:02}.jpg'))
save('revisit_groups.csv',group_rows)
decisions={r['code']:r for r in group_rows}
photo_rows=[dict(**r,new_disposition=decisions[r['code']]['disposition'],
            new_reason=decisions[r['code']]['reason']) for r in cases_in_review.values()]
save('revisit_photos.csv',photo_rows)
restored={r['case'] for r in photo_rows if r['new_disposition']=='retain provisionally'}
assert len(restored)==6
blocked_hashes={r['sha256'] for r in disputes+lock['items']+read(S/'negatives_821l/liu_controls.csv')}|excluded
eval_rows=[r for r in audit if r['split']!='train']
eval_components={r['component'] for r in eval_rows}
strong=nx.Graph((a,b) for a,b,e in G.edges(data=True) if e['weight']==0)
for comp in nx.connected_components(strong):
    if {r['group'] for r in audit if r['case'] in restored}&comp:
        assert not comp&bad
        assert all(r['case'] in restored for r in audit if r['group'] in comp and r['case'] in cases_in_review)
arms=[]
for arm in ['baseline','diverse']:
    old={r['case']:r for r in read(HERE/(arm+'_draft.csv'))}
    added={r['case']:dict(**r,screen='retained after second review',training_release=0) for r in audit if r['case'] in restored}
    assert len(old)==591 and not set(old)&set(added)
    rows=list((old|added).values())
    assert all(r['split']=='train' and r['role'] in ('shared',arm+'_only') for r in rows)
    assert not {r['sha256'] for r in rows}&blocked_hashes
    assert not {r['component'] for r in rows}&eval_components
    assert not {r['group'] for r in rows}&bad
    assert len({r['sha256'] for r in rows})==len(rows)==597
    assert all(r['training_release'] in ('0',0) for r in rows)
    save(arm+'_revisit_draft.csv',rows)
    print(arm,len(rows),len({r['group'] for r in rows}),Counter(r['target'] for r in rows),
          Counter(r['source'] for r in rows),sum(len(json.loads(r['boxes'])) for r in rows))
    arms.append(set(old)|set(added))
assert len(arms[0]&arms[1])==582 and len(arms[0]^arms[1])==30
assert not json.loads((J/'design.json').read_text())['training_enabled']
assert len(read(J/'runs.csv'))==18 and all(r['status']=='BLOCKED' for r in read(J/'runs.csv'))
assert not m['released']
print('Review dispositions',Counter(r['new_disposition'] for r in photo_rows))
print('Review per class',Counter(r['target'] for r in photo_rows))
print('Restored',sorted(restored))

