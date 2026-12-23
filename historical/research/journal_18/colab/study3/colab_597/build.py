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
for f,h in json.loads((O.parents[2]/'study3_development/panel_snapshot.json').read_text())['sha256'].items():
    assert hashlib.sha256((O.parents[2]/'study3_development'/f).read_bytes()).hexdigest()==h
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
**Study 3 development package, 597 training photos per arm.** Default Run all only inspects the setup. Put inputs.zip in MyDrive/Fabric_Journal_18/study3_597/. Use a fresh GPU runtime for each run ID.

{note} Both arms use RGB letterboxing to 640, 50 planned epochs and final weights. The 15 Liu slots change texture and photo identity. The 28 Pathirana photos measure cross-source behavior. The separate 22 Liu negatives measure within-source alarms only. All evaluations reuse development material. No independent test result can be inferred.""",'markdown')
    add(f"""MODEL={model!r}
RUNS={choices!r}
RUN_ID=RUNS[0]
SHA={sha!r}
CHECK_DATA=False
INSTALL=False
START=False
SMOKE=False
RESUME=False
SUMMARIZE=False
print(*RUNS,sep='\\n')""")
    add(f"""import sys,subprocess,tempfile,zipfile,hashlib,json
from pathlib import Path
if INSTALL:
    subprocess.run([sys.executable,'-m','pip','install','torch==2.11.0','torchvision==0.26.0','scipy','pillow']+{([extra] if extra else [])!r},check=True)
    report=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    print(report.stdout,report.stderr)
    if report.returncode not in (0,1) or (report.returncode and not report.stdout.strip()):
        report.check_returncode()
if INSTALL or START or SMOKE:
    import torch, torchvision, scipy, PIL
    from torchvision.ops import nms
    if MODEL=='YOLO26n':
        import ultralytics
        from ultralytics import YOLO
        print('Ultralytics',ultralytics.__version__)
    elif MODEL=='RF_DETR_Nano':
        from rfdetr import RFDETRNano
    else:
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    print('PyTorch',torch.__version__,'TorchVision',torchvision.__version__)
    if SMOKE or START:
        if not torch.cuda.is_available():
            raise RuntimeError('Select a GPU runtime and check PyTorch CUDA support.')
        nms(torch.tensor([[0.,0.,2.,2.]],device='cuda'),torch.ones(1,device='cuda'),0.5)
        print('GPU check passed',torch.cuda.get_device_name())""")
    add("## Shared image conversion, scoring and safety checks\nThe next cells define local modules. They make no predictions.",'markdown')
    add("""import importlib
work=Path(tempfile.mkdtemp(prefix='study3_'))
sys.path.insert(0,str(work))
def module(name,source):
    (work/(name+'.py')).write_text(source,encoding='utf8')
    sys.modules.pop(name,None)
    importlib.invalidate_caches()""")
    for name in ['dataset','metrics','checks','paired','models','smoke_test']:
        code=(O/(name+'.py')).read_text(encoding='utf-8-sig')
        compile(code,name,'exec')
        add("module("+repr(name)+",r'''\n"+code+"\n''')")
    add("""## Data preflight
Verify the archive before extraction. Run synthetic metrics and convert the selected arm in a fresh temporary folder. An unavailable validation cutoff means the 90% recall target could not be reached. No fallback threshold is optimized on the panel.""",'markdown')
    add("""if CHECK_DATA or SMOKE or START or SUMMARIZE:
    from google.colab import drive
    drive.mount('/content/drive')
    base=Path('/content/drive/MyDrive/Fabric_Journal_18/study3_597')
    archive=base/'inputs.zip'
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA:
            raise ValueError('Incorrect bundle')
    root=Path('/content')/('study3_'+SHA[:12]) if START else work/'inputs'
    root.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    manifest=json.loads((root/'manifest.json').read_text())
    if RUN_ID not in RUNS:
        raise ValueError('Wrong model or seed')
    if CHECK_DATA and START:
        raise ValueError('Use CHECK_DATA in a separate runtime, or turn it off for START')
    selected=next(r for r in manifest['schedule'] if r['run_id']==RUN_ID)
    if CHECK_DATA:
        from checks import check
        from dataset import prepare
        check(manifest)
        dest,rows,names=prepare(root,selected['arm'])
        print('Prepared',dest,names,len(rows),'scoring rows, including validation')""")
    add("""## GPU smoke test and optional development fit
SMOKE runs one disposable epoch and reloads its checkpoint using only a handful of fitting photos. START runs that smoke test first, then begins the selected 50-epoch fit if it passes. Use a fresh runtime and CHECK_DATA off for a full run or resume.""",'markdown')
    add("""if SMOKE or START:
    from smoke_test import smoke
    receipt=smoke(root,selected,SHA)
if START:
    from models import run
    metrics=run(root,RUN_ID,base,SHA,start=START,resume=RESUME,smoke_receipt=receipt)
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
            assert not scope['START'] and not scope['CHECK_DATA'] and not scope['SMOKE']
            sys.path.remove(str(scope['work']))
        finally:
            tempfile.tempdir=before
files=[O/(m+'.ipynb') for m in models]+[O/'inputs.zip']
(O/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))

