from pathlib import Path
import csv,hashlib,json,zipfile
from collections import Counter
D=Path(__file__).resolve().parent
def rows(n):
    with (D/n).open(encoding='utf8') as f:return list(csv.DictReader(f))
if not __debug__:raise RuntimeError('Enable assertions')
for p in D.glob('*.py'):compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
log=(D/'validate.log').read_text(encoding='utf8')
assert sum(l.startswith('PASS') for l in log.splitlines())==8
n=json.loads((D/'YOLO26n_Detection_Resume.ipynb').read_bytes())
h=(D/'SHA256.txt').read_text().split()[0]
assert h in ''.join(n['cells'][4]['source'])
z=D/'Fabric_Detection_821J.zip'
assert hashlib.sha256(z.read_bytes()).hexdigest()==h
ledger=rows('any_defect_ledger.csv')
a=rows('fold_full_train.csv')
assert len(ledger)==len({r['sha256'] for r in ledger})==2926
assert len(a)==len({r['sha256'] for r in a})==1114
assert {r['sha256'] for r in a}=={r['sha256'] for r in ledger if r['status'] in ('reviewed','archive')}
assert sum(len(json.loads(t['xyxy'])) for t in a)==1405
assert len({r['unit'] for r in a})==440
with zipfile.ZipFile(z) as package:
    assert len([x for x in package.namelist() if x.endswith('.jpg')])==1153
    for p in D.glob('fold_*.csv'):assert package.read(p.name)==p.read_bytes()
held=[]
for i in ('1','2','3','full'):
    train=rows('fold_'+i+'_train.csv')
    check=rows('fold_'+i+'_held.csv')
    for key in ('sha256','component','case','group','unit'):
        assert not {r[key] for r in check}&{r[key] for r in train}
    if i!='full':held.extend(check)
assert len(held)==len({r['sha256'] for r in held})==205
print('PASS: source ledger, notebook, archive, manifests, model loaders, split exclusions')
