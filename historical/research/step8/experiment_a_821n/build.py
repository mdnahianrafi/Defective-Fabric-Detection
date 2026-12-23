"""Generate the single-run Colab notebook from the verified 8.21M release."""
import json, hashlib, csv
from pathlib import Path
D=Path(__file__).resolve().parent
M=D.parent/'reconciliation_821m'
digest,name=(M/'SHA256.txt').read_text().split()
with (M/name).open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==digest
for role,count in [('train',1111),('held',39)]:
    with (M/f'fold_full_{role}.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==count and {r['source'] for r in rows}==({'Islam','Pathirana'} if role=='train' else {'Pathirana'})
nb=json.loads((M/'YOLO26n_821M_Resume.ipynb').read_bytes())
cells=nb['cells']
def put(i,s):
    if cells[i]['cell_type']=='code':
        compile(s,'cell','exec')
    cells[i]['source']=s.splitlines(True)
put(0,'''# Experiment A · Islam and Pathirana
One exploratory YOLO26n fit on 1,111 images. The held-out test contains 33 positive and six negative Pathirana images. Its results describe this development set only. 651 archive labels remain under review.

Select a GPU and run all cells. Connect Drive and choose Fabric_Detection_821M.zip from your computer when prompted. Use one session at a time. On interruption run all cells again with the same Drive account. The last verified epoch is restored. A partial epoch may repeat. Only use your own trusted checkpoints.''')
put(1,'''from google.colab import drive, files
from pathlib import Path
import torch, hashlib, os
assert torch.cuda.is_available(), "Select a GPU runtime and rerun."
print(torch.cuda.get_device_name(0))
drive.mount('/content/drive')
folder=Path('/content/drive/MyDrive/Fabric_Experiment_A_821N')
folder.mkdir(parents=True,exist_ok=True)
archive=folder/'Fabric_Detection_821M.zip'
expected='''+repr(digest)+'''
def checksum(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
if not archive.exists():
    print('Choose Fabric_Detection_821M.zip')
    upload=files.upload()
    assert len(upload)==1
    data=next(iter(upload.values()))
    assert hashlib.sha256(data).hexdigest()==expected, 'Wrong ZIP. Rerun and select the original 821M archive.'
    tmp=archive.with_suffix('.partial')
    tmp.write_bytes(data)
    assert checksum(tmp)==expected
    os.replace(tmp,archive)
    del upload,data
assert checksum(archive)==expected
print('Verified dataset',archive)
print('Saved epochs',sorted(p.name for p in folder.glob('yolo_100_v1/*/epoch_*.json')))''')
put(4,''.join(cells[4]['source']).replace('/MyDrive/Fabric_821M','/MyDrive/Fabric_Experiment_A_821N').replace('/content/fabric_821m','/content/fabric_experiment_a_821n'))
put(6,"subprocess.run([sys.executable,'-u','/content/colab_train.py','full'],cwd='/content',check=True)")
put(7,'''import json,zipfile
result=folder/'yolo_100_v1'
run=result/'yolo26n_ffull_s20261213'
metrics=json.loads((result/'full_metrics.json').read_bytes())
assert metrics['images']==39 and metrics['TP']+metrics['FN']==33 and metrics['TN']+metrics['FP']==6
marker=json.loads((run/'epoch_0100.json').read_bytes())
assert marker['epoch']==100 and marker['config']['data']==expected
assert checksum(run/'epoch_0100.pt')==marker['hashes']['.pt']
assert checksum(run/'epoch_0100.csv')==marker['hashes']['.csv']
out=folder/'Experiment_A_results.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for path in [result/'full_metrics.json',run/'development_metrics.json',run/'predictions.json',run/'epoch_0100.json',run/'epoch_0100.csv',*sorted(run.glob('start_*.json'))]:
        z.write(path,path.name)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
print('Held-out test', {key:metrics[key] for key in ['TP','TN','FP','FN','balanced_accuracy','localization_recall','type_accuracy_given_match','typed_recall']})
print('Saved in Drive',out)
files.download(str(out))''')
for c in cells:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'cell','exec')
src=''.join(cells[4]['source'])
assert digest in src and '/MyDrive/Fabric_Experiment_A_821N' in src
(D/'Experiment_A.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
print('PASS')
