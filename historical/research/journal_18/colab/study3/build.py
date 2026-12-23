"""Generate standalone Colab notebooks and execute their safe cells locally."""
from pathlib import Path
import json, hashlib, tempfile, zipfile, sys, os
from collections import Counter
from checks import check
O=Path(__file__).resolve().parent
os.chdir(O)
with open('inputs.zip','rb') as f:
    sha=hashlib.file_digest(f,'sha256').hexdigest()
with zipfile.ZipFile('inputs.zip') as z:
    manifest=json.loads(z.read('manifest.json'))
    assert len(z.namelist())==len(manifest['items'])+1
    for r in manifest['items']:
        assert hashlib.sha256(z.read(r['file'])).hexdigest()==r['sha256']
check(manifest)
for f,h in json.loads((O.parents[1]/'study3_development/panel_snapshot.json').read_text())['sha256'].items():
    assert hashlib.sha256((O.parents[1]/'study3_development'/f).read_bytes()).hexdigest()==h
schedule=manifest['schedule']
assert len(schedule)==len(set(r['run_id'] for r in schedule))==18
models={'YOLO26n':('ultralytics==8.4.236','YOLO center labels, empty clean files, microbatch 4.'),
        'FasterRCNN_ResNet50_FPN_v2':('','One-based foreground IDs, empty 0 by 4 clean tensors, microbatch 2 with two accumulation steps.'),
        'RF_DETR_Nano':('rfdetr[train]==1.13.2','Zero-based COCO IDs, retained clean image rows, microbatch 1 with four accumulation steps.')}
def add(s,kind='code'):
    cell=dict(cell_type=kind,metadata={},source=s.strip().splitlines(True))
    if kind=='code':
        cell.update(execution_count=None,outputs=[])
    cells.append(cell)
for model,(extra,note) in models.items():
    cells=[]
    choices=[r['run_id'] for r in schedule if r['model']==model]
    assert len(choices)==6
    add(f"""# Study 3 · {model}
**Blocked draft for historical development evaluation**. No model will train on Run all. Use a fresh Colab runtime for each run. To check the data, place inputs.zip in MyDrive/Fabric_Journal_18/study3/ and set CHECK_DATA to True. No upload is required for code inspection.

{note} Both arms use RGB letterboxing to 640, 50 planned epochs and final weights. The 15 Liu slots change texture and photo identity. The 28 Pathirana photos measure cross-source behavior. The separate 22 Liu negatives measure within-source alarms only. All evaluations reuse development material. No independent test result can be inferred.""",'markdown')
    add(f"""MODEL={model!r}
RUNS={choices!r}
RUN_ID=RUNS[0]
SHA={sha!r}
CHECK_DATA=False
INSTALL=False
START=False
RESUME=False
SUMMARIZE=False
print(*RUNS,sep='\\n')""")
    add(f"""import sys,subprocess,tempfile,zipfile,hashlib,json
from pathlib import Path
if INSTALL:
    subprocess.run([sys.executable,'-m','pip','install','torch==2.11.0','torchvision==0.26.0','scipy','pillow']+{([extra] if extra else [])!r},check=True)
    subprocess.run([sys.executable,'-m','pip','check'],check=True)""")
    add("## Shared image conversion, scoring and safety checks\nThe next cells define local modules. They make no predictions.",'markdown')
    add("""import importlib
work=Path(tempfile.mkdtemp(prefix='study3_'))
sys.path.insert(0,str(work))
def module(name,source):
    (work/(name+'.py')).write_text(source,encoding='utf8')
    sys.modules.pop(name,None)
    importlib.invalidate_caches()""")
    for name in ['dataset','metrics','checks','paired','models']:
        code=(O/(name+'.py')).read_text(encoding='utf-8-sig')
        compile(code,name,'exec')
        add("module("+repr(name)+",r'''\n"+code+"\n''')")
    add("""## Data preflight
Verify the archive before extraction. Run synthetic metrics and convert the selected arm in a fresh temporary folder. An unavailable validation cutoff means the 90% recall target could not be reached. No fallback threshold is optimized on the panel.""",'markdown')
    add("""if CHECK_DATA or START or SUMMARIZE:
    from google.colab import drive
    drive.mount('/content/drive')
    base=Path('/content/drive/MyDrive/Fabric_Journal_18/study3')
    archive=base/'inputs.zip'
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA:
            raise ValueError('Incorrect bundle')
    root=work/'inputs'
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    manifest=json.loads((root/'manifest.json').read_text())
    if RUN_ID not in RUNS:
        raise ValueError('Wrong model or seed')
    selected=next(r for r in manifest['schedule'] if r['run_id']==RUN_ID)
    if CHECK_DATA:
        from checks import check
        from dataset import prepare
        check(manifest)
        dest,rows,names=prepare(root,selected['arm'])
        print('Prepared',dest,names,len(rows),'scoring rows, including validation')""")
    add("""## Fit and export after release only
The draft manifest blocks this step even if START is changed. Start or resume from a fresh runtime with CHECK_DATA off. Use only trusted checkpoints. A failed image prevents scoring. Keep the last epoch and save the predictions before calculating metrics.""",'markdown')
    add("""if START:
    if CHECK_DATA or manifest['released'] is not True:
        raise PermissionError('No fit allowed in this draft')
    from models import run
    metrics=run(root,RUN_ID,base,SHA,start=START,resume=RESUME)
    print(metrics['points']['0.25']['false_alarm'],metrics['auroc'])
else:
    print('Training disabled')""")
    add("""## Compare all six completed runs for this detector
Inspect 0.25, validation-selected thresholds and the sensitivity table. Report uncertainty per photo proportion. Seed spread describes fitting variation. A loss of one localized photo triggers review. Stain AP, PR and typing are supplemental.""",'markdown')
    add("""if SUMMARIZE:
    from paired import paired
    report=paired(base/SHA,MODEL,manifest['schedule'])
    (base/SHA/(MODEL+'_paired.json')).write_text(json.dumps(report,indent=2))
    print(report)""")
    path=O/(model+'.ipynb')
    path.write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(
        kernelspec=dict(name='python3',display_name='Python 3',language='python'),accelerator='GPU'),cells=cells),indent=1),encoding='utf8')
    scope={}
    with tempfile.TemporaryDirectory(dir=O) as td:
        before=tempfile.tempdir
        tempfile.tempdir=td
        try:
            for cell in json.loads(path.read_text(encoding='utf8'))['cells']:
                if cell['cell_type']=='code':
                    exec(compile(''.join(cell['source']),path.name,'exec'),scope)
            assert not scope['START'] and not scope['CHECK_DATA']
            sys.path.remove(str(scope['work']))
        finally:
            tempfile.tempdir=before
files=[O/(m+'.ipynb') for m in models]+[O/'inputs.zip']
(O/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))

