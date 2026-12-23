from pathlib import Path
import json,csv,hashlib,collections
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
J=S/'reconstruction_821j'
def load(p):return json.loads(p.read_bytes())
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
 with (D/name).open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
if not __debug__:raise RuntimeError('Enable assertions')
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock)==load(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref=load(lock)
ex=ref['fit_and_tuning_exclusions']
stage=Path(ref['source_roots']['aitex_staging'])
inv=read(S/'scale_820/inventory.csv')
by={t['path']:t for t in inv}
group={t['path']:t for t in read(R/'step2/provisional_groups.csv')}
step3=read(R/'step3/custody_only/sample_key.csv')
step6=load(R/'step6/custody_only/sample_key.json')['records']
liu=[r for r in inv if r['source']=='Liu/FID']
clean=[r for r in read(stage/'audit/aitex_inventory.csv') if r['class']=='clean' and r['name_format']=='canonical']
strip=read(S/'integration_813/strips.csv')
train=read(J/'fold_full_train.csv')
held=read(J/'fold_full_held.csv')
