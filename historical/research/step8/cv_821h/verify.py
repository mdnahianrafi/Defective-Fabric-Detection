import csv,json,hashlib
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):
    with (D/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
for n,h in json.loads((D/'checksums.json').read_bytes()).items():
    assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h
pool={r['case']:r for r in read('folds_3.csv')}
assert len(pool)==213 and all(r==pool[r['case']] for r in read('../cv_821e/folds_3.csv'))
seen=Counter()
for i in '123':
    for role in ['held','train']:
        rows=read(f'fold_{i}_{role}.csv')
        assert len(rows)==len({r['case'] for r in rows})==(71 if role=='held' else 142)
        for r in rows:
            k=r['case']
            assert r==dict(pool[k],role=role)
            assert (r['held_fold']==i)==(role=='held')
            if role=='held':seen[k]+=1
assert seen==Counter(pool.keys())
print('PASS',Counter((r['source'],r['target']) for r in pool.values()))
