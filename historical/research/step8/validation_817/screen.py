"""Re-use Step 8.12 in read-only mode. No predictions or new split."""
import csv, hashlib, json, runpy
from collections import Counter
from pathlib import Path

D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
if not __debug__:
    raise RuntimeError('Assertions required')
a=runpy.run_path(str(S/'utilization_812/audit.py'))
rows=a['rows']
inv=a['inv']
eligible=[p for p in a['pool'] if not a['flags'][p]]
assert len(eligible)==245
bad={a['scene'][x[k]] for x in rows(R/'step5/pair_screen.csv')
     if x['review_decision']=='uncertain' for k in ('group_a','group_b')}
prior={a['scene'][x['group_id']] for x in rows(R/'step3/custody_only/sample_key.csv')}
prior.update(x['group_id'] for x in json.loads((R/'step6/custody_only/sample_key.json').read_bytes())['records'])
prior.update(r['unit'] for r in rows(S/'combined_816/manifest.csv'))
prior.update(a['past']|set(a['by_group'])|a['pairs']|a['holds'])
prior.update(a['excluded']['groups'])
seen_hashes={x['sha256'] for x in rows(S/'combined_816/manifest.csv')+rows(S/'pilot_02/manifest.csv')}
records=[]
for p in sorted(eligible):
    i=inv[p]
    unit=i['group_id']
    if unit in bad|prior or i['sha256'] in seen_hashes:
        continue
    assert not a['protected'](i)
    order=hashlib.sha256(('817-v1|'+unit).encode()).hexdigest()
    records.append(dict(order=order,unit=unit,sha256=i['sha256'],folder_hint=i['folder'],
                        path=p,status='unreviewed',assigned='no'))
records.sort(key=lambda r:r['order'])
assert len(records)==len({r['unit'] for r in records})==len({r['sha256'] for r in records})
with (D/'candidate_inventory.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
print('After exclusions',Counter(r['folder_hint'] for r in records))
