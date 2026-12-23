"""Build a separate B package from the frozen A data and screened Liu cohorts."""
import csv, hashlib, io, json, zipfile
from pathlib import Path
D=Path(__file__).resolve().parent
M=D.parent/'reconciliation_821m'
ROOT=D.parents[2]/'Dataset Images/Dataset_for_Model'
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(rows):
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()
with (D/'liu_native_review.csv').open() as f:
    liu=[r for r in csv.DictReader(f) if r['native_decision']=='visual clean']
with (D.parent/'negatives_821l/liu_controls.csv').open() as f:
    controls=list(csv.DictReader(f))
assert len(controls)==199
a=M/'Fabric_Detection_821M.zip'
with a.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==(M/'SHA256.txt').read_text().split()[0]
added={}
payload={}
with zipfile.ZipFile(a) as src:
    plans={}
    for role,n,cohort in [('train',32,'Liu train candidate'),('held',23,'Liu clean test candidate')]:
        key=f'fold_full_{role}.csv'
        old=list(csv.DictReader(io.StringIO(src.read(key).decode())))
        add=[dict(case=r['id'],source='Liu',path=r['path'],sha256=r['sha256'],group=r['group'],unit=r['group'],
                  width='420',height='570',target='background',xyxy='[]',evidence='native visual clean',
                  soft_hold='0',archive_split='',component=r['group'],role=role) for r in liu if r['pool']==cohort]
        assert len(add)==n
        rows=old+add
        added[role]=rows
        payload[key]=encode(rows)
        plans[role]=len(rows)
        for r in rows:
            path='pool/'+r['case']+'.jpg'
            raw=(ROOT/r['path']).read_bytes() if r['source']=='Liu' else src.read(path)
            assert sha(raw)==r['sha256']
            payload[path]=raw
    for k in ('case','sha256','group','unit','component'):
        assert not {r[k] for r in added['train']}&{r[k] for r in added['held']}
    for k in ('sha256','group'):
        assert not {r[k] for r in controls}&{r[k] for rows in added.values() for r in rows}
    for name in ('classes.json','prepare.py','metrics.py','within_source.py'):
        payload[name]=src.read(name)
    payload['plans.json']=json.dumps({'full':plans}).encode()
payload['checksums.json']=json.dumps({n:sha(raw) for n,raw in payload.items()}).encode()
out=D/'Fabric_Experiment_B.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for n,raw in payload.items():z.writestr(n,raw)
with zipfile.ZipFile(out) as z:assert z.testzip() is None
with out.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
nb=json.loads((D.parent/'experiment_a_821n/Experiment_A.ipynb').read_bytes())
for c in nb['cells']:
    s=''.join(c['source'])
    s=s.replace('Fabric_Experiment_A_821N','Fabric_Experiment_B').replace('fabric_experiment_a_821n','fabric_experiment_b')
    s=s.replace('Fabric_Detection_821M.zip','Fabric_Experiment_B.zip').replace((M/'SHA256.txt').read_text().split()[0],digest)
    s=s.replace('epochs=100','epochs=50').replace('epoch_0100','epoch_0050').replace("==100","==50").replace('yolo_100_v1','yolo_50_v1')
    s=s.replace("metrics['images']==39","metrics['images']==62").replace("metrics['TN']+metrics['FP']==6","metrics['TN']+metrics['FP']==29")
    s=s.replace("out=folder/'Experiment_A_results.zip'","out=folder/'Experiment_B_results.zip'")
    if c['cell_type']=='markdown':
        s=s.replace('Experiment A · Islam and Pathirana','Experiment B · Additional Liu negatives').replace('1,111 images','1,143 images').replace('six negative Pathirana images','six negative Pathirana images plus 23 separate Liu negatives').replace('Its results describe this development set only.','Report Pathirana development and Liu false alarms separately.')
    if c['cell_type']=='code':compile(s,'colab cell','exec')
    c['source']=s.splitlines(True)
(D/'Experiment_B.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
print(plans,digest)
