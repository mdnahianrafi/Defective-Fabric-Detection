from pathlib import Path
import json,ast,zipfile,tempfile,shutil
from metrics import assess
D=Path(__file__).resolve().parent
P=D.parent/'pilot_02'
nb=json.loads((P/'Pilot_02_Stain.ipynb').read_bytes())
cells=nb['cells']
def get(n):
    return ''.join(cells[n]['source'])
def put(n,s):
    if cells[n]['cell_type']=='code':
        ast.parse(s)
    cells[n]['source']=s.splitlines(True)

put(0,'# Step 8.8 · Pathirana stain learning check\nUse a T4. Run once, in order. Select the unchanged pathirana_pilot_02.zip when prompted. Only development images are used.')
verify=get(1)
put(1,verify.replace('assert sha(archive.read_bytes())',"""if not archive.exists():
    from google.colab import files
    uploaded=files.upload()
    assert archive.exists(), 'Upload pathirana_pilot_02.zip with its original filename'
assert sha(archive.read_bytes())"""))
put(4,'## Thirty epochs from the original pretrained weights\nOne seed, unchanged 28/7 split. The final epoch is the fixed comparison. Keep the library best checkpoint separately for descriptive analysis.')
initial=json.loads((P/'analysis/verified_run.json').read_bytes())['initial_sha256']
train=get(5).replace('Pilot_02_', 'Step_8_8_').replace("name='smoke'","name='stain30'").replace('epochs=1,','epochs=30,patience=100,').replace('model.train(',f"assert meta['initial_sha256']=='{initial}', 'Unexpected pretrained weights'\nmodel.train(")
put(5,train+"""
with (run/'results.csv').open() as f:
    history=[{k.strip():float(v) for k,v in row.items()} for row in csv.DictReader(f)]
assert [row['epoch'] for row in history]==list(range(1,31))
metric='metrics/mAP50-95(B)'
peak=max(history,key=lambda r:r[metric])
print('First peak AP50-95 epoch',peak['epoch'],'value',peak[metric])
for r in [history[i] for i in [0,4,9,14,19,24,29]]:
    print(int(r['epoch']),{k:v for k,v in r.items() if k.startswith(('metrics/','train/box','val/box'))})
""")
put(6,'## Audit both checkpoint exports\nThe 0.001 score floor and 0.25 comparison are diagnostics. The 100-box cap is recorded. Invalid boxes stay in the raw JSON and are excluded from scoring.')
put(7,(D/'metrics.py').read_text()+"""
photos=sorted((dataset/'images/val').glob('*.jpg'))
for tag in ('last','best'):
    path=run/'weights'/f'{tag}.pt'
    check=YOLO(str(path))
    assert check.names=={0:'visible_stain'}
    raw={}
    for p in photos:
        r=check.predict(source=str(p),imgsz=640,rect=False,device=0,conf=0.001,max_det=100,verbose=False)[0]
        raw[p.stem]=r.boxes.data.cpu().tolist()
    dest=work/f'{tag}_predictions.json'
    dest.write_text(json.dumps(raw,allow_nan=False))
    stats=assess(raw,records)
    assert stats==assess(json.loads(dest.read_text()),records)
    stats['checkpoint_sha256']=sha(path.read_bytes())
    (work/f'{tag}_audit.json').write_text(json.dumps(stats,indent=2))
    print(tag,{k:v for k,v in stats.items() if k!='cases'})
    if stats['saturated'] or stats['invalid']:
        print('Warning: capped predictions or invalid geometry. Review the audit before interpretation.')
""")
put(8,'## Download before disconnecting\nSave the Step_8_8 ZIP. If the diagnostics fail, run this export separately to preserve the training files.')
put(9,get(9).replace("smoke/weights/last.pt","stain30/weights/last.pt"))
for c in cells:
    if c['cell_type']=='code':
        ast.parse(''.join(c['source']))
with tempfile.TemporaryDirectory() as t:
    shutil.copy(P/'pathirana_pilot_02.zip',t)
    context={}
    exec(get(1).replace("Path('/content')",'Path('+repr(t)+')'),context)
    with zipfile.ZipFile(P/'Pilot_02_20261214_111756.zip') as z:
        result=assess(json.loads(z.read('validation_predictions.json')),context['records'])
    assert [result[x] for x in ['invalid','saturated','hits_floor','hits_025','negative_alarms_025']]==[66,7,1,0,1]
    print('Previous run reproduced')
(D/'Step_8_8_Stain_30.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
script='\n\n'.join(get(i) for i in [1,3,5,7,9])
ast.parse(script)
(D/'step88.py').write_text(script,encoding='utf8')
