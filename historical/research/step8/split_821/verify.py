from screen import *
from collections import Counter
p=rows(D/'proposal.csv')
q=rows(D/'queue.csv')
assert len(p)==115 and len(q)==209
train=[r for r in p if r['role']=='train']
assert len(train)==72
for r in train:
    x=inv[r['path']]
    assert x['links_reserved']==x['links_val']=='0'
    assert x['prior_pilot']!='validation'
print('units',len({r['unit'] for r in train}), 'boxes',sum(len(json.loads(r['xyxy'])) for r in train))
for role in sorted({r['role'] for r in p}):
    print(role,[r['case'] for r in p if r['case'].startswith('Q') and r['role']==role])
for r in rows(D/'inspect.csv'):
    if not (r['a'].startswith('W') or r['b'].startswith('W')):
        assert len({x['unit'] for x in p if x['case'] in (r['a'],r['b'])})==1
assert sum(int(b['images']) for b in rows(D/'batches.csv'))==198
assert all(inv[r['path']]['linked_groups']=='0' for r in q)
items=['proposal.csv','queue.csv','inspect.csv','pairs.csv','images.csv','batches.csv','../scale_820/step_8_20_review.json','../scale_820/reviewed.csv','../scale_820/review_audit.csv']
(D/'snapshot.json').write_text(json.dumps({i:hashlib.sha256((D/i).read_bytes()).hexdigest() for i in items},indent=2))
