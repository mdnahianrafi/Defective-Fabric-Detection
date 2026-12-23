from pathlib import Path
p=Path('../packages_821i')
s=(p/'colab_train.py').read_text().replace('Fabric_821I','Fabric_821J').replace('fabric_821i','fabric_821j').replace('Fabric_CV_821I.zip','Fabric_Detection_821J.zip').replace((p/'SHA256.txt').read_text().split()[0],Path('SHA256.txt').read_text().split()[0])
s=s.replace('from prepare import prepare,names','from prepare import prepare,names,plans\nfrom metrics import evaluate,score,csv\nimport gc')
s=s.replace('def run(plan):','def run(plan):').replace("    if epoch==settings['epochs']:\n        print(tag,'already completed',pt)\n        return\n",'')
s=s.replace("    if dest.exists():\n        # Replace only the disposable local data cache, never any Drive files.\n        dest.rename(Path(tempfile.mkdtemp(dir=local))/'prior')\n    dest=prepare(fold)", """    dest=prepare(fold)
    if epoch==settings['epochs']:
        print(tag,'completed, skipping training')
        return evaluate(YOLO(str(pt)),local,fold,folder,names)""")
s=s.replace("local.mkdir(exist_ok=True)","""local.mkdir(exist_ok=True)
# Each extraction uses a private run directory. Keep the training path stable across restarts.
cache=local/'dataset'
if cache.exists():
    assert cache.is_dir() and not cache.is_symlink() and (cache/'.our_cache').is_file()
    cache.rename(Path(tempfile.mkdtemp(dir=local))/'previous')
cache.mkdir()
(cache/'.our_cache').touch()
local=cache""")
s=s.replace("==142","==plans[fold]['train']")
s=s[:s.index('for plan in json.loads')]+'''    del model
    gc.collect()
    torch.cuda.empty_cache()
    return evaluate(YOLO(str(latest(folder,config)[1])),local,fold,folder,names)
mode=sys.argv[1]
assert mode in ('full','cv')
combined={}
all_rows=[]
for fold in (['full'] if mode=='full' else ['1','2','3']):
    predictions=run(dict(id=f'yolo26n_f{fold}_s20261213',model='yolo26n',fold=fold,seed=20261213))
    assert not combined.keys() & predictions.keys()
    combined.update(predictions)
    with (local/f'fold_{fold}_held.csv').open() as f:all_rows.extend(csv.DictReader(f))
    gc.collect()
    torch.cuda.empty_cache()
report=score(all_rows,combined,names)
report['mode']=mode
report['by_source']={}
for src in sorted({r['source'] for r in all_rows}):
    sub=[r for r in all_rows if r['source']==src]
    report['by_source'][src]=score(sub,{r['case']:combined[r['case']] for r in sub},names)
out=root/'yolo_100_v1'/f'{mode}_metrics.json'
out.write_text(json.dumps(report,indent=2))
print('Saved',out)
print(json.dumps(report,indent=2))
'''
Path('colab_train.py').write_text(s)
PY=Path('colab_train.py')
compile(s,str(PY),'exec')
n=(p/'notebook.py').read_text().replace('821I','821J').replace('Fabric_CV_821J','Fabric_Detection_821J').replace('YOLO26n_Resume','YOLO26n_Detection_Resume')
n=n.replace('Three development folds','Detect defects and identify their type').replace('This notebook uses 100 epochs per fold','Choose full for one 1,114-image fit and the 39-photo Pathirana check. Choose cv for three supplementary internal runs and pooled predictions on 205 reviewed photos. Run the modes separately. The archive is a development candidate with unresolved resemblance to the reserved benchmark. Never score those reserved images. This notebook uses 100 epochs per run')
n=n.replace('Held photos are reserved for a separate evaluation.', 'Only the terminal checkpoint is evaluated on the held images at confidence 0.25. Missing denominators are null. No benchmark scoring.')
n=n.replace("('storage.py','colab_train.py')","('storage.py','metrics.py','colab_train.py')")
n=n.replace("subprocess.run([sys.executable,'-u','/content/colab_train.py']",'''mode = 'full'  # 'cv' runs the three internal folds instead
subprocess.run([sys.executable,'-u','/content/colab_train.py',mode]''')
Path('notebook.py').write_text(n)
