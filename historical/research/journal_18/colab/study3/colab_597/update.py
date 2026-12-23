from pathlib import Path
def edit(file,changes):
    p=Path(file)
    text=p.read_text(encoding='utf-8-sig')
    for old,new in changes:
        assert old in text,old
        text=text.replace(old,new)
    p.write_text(text,encoding='utf8')

edit('dataset.py',[("(1018 if split=='train' else 30)","(data['training_count'] if split=='train' else data['validation_count'])")])
edit('models.py',[
    ('seed,names,resume):','seed,names,resume,epochs=50):'),
    ('range(first,50)','range(first,epochs)'),
    ("epochs=50,imgsz=640","epochs=epochs,imgsz=640"),
    ('epochs=50,seed=seed','epochs=epochs,seed=seed'),
    ('checkpoint_interval=50','checkpoint_interval=epochs'),
    ('def run(root,run_id,drive,sha,start=False,resume=False):','def run(root,run_id,drive,sha,start=False,resume=False,smoke_receipt=None):'),
    ("    if not start or manifest['released'] is not True:\n        raise PermissionError('Draft only. No training release.')","    if not start or manifest.get('stage') != 'development_597' or smoke_receipt != (run_id, sha):\n        raise PermissionError('Select START and pass the GPU smoke test for this run and bundle.')")
])
edit('build.py',[
    ('O.parents[1]', 'O.parents[2]'),
    ("**Blocked draft for historical development evaluation**. No model will train on Run all. Use a fresh Colab runtime for each run. To check the data, place inputs.zip in MyDrive/Fabric_Journal_18/study3/ and set CHECK_DATA to True. No upload is required for code inspection.","**Study 3 development package, 597 training photos per arm.** Default Run all only inspects the setup. Put inputs.zip in MyDrive/Fabric_Journal_18/study3_597/. Use a fresh GPU runtime for each run ID."),
    ('START=False\nRESUME=False','START=False\nSMOKE=False\nRESUME=False'),
    ("'checks','paired','models'","'checks','paired','models','smoke_test'"),
    ("if CHECK_DATA or START or SUMMARIZE:","if CHECK_DATA or SMOKE or START or SUMMARIZE:"),
    ("MyDrive/Fabric_Journal_18/study3'","MyDrive/Fabric_Journal_18/study3_597'"),
    ("    root=work/'inputs'","    root=Path('/content')/('study3_'+SHA[:12]) if START else work/'inputs'"),
    ("    with zipfile.ZipFile(archive) as z:\n        z.extractall(root)","    root.mkdir(exist_ok=False)\n    with zipfile.ZipFile(archive) as z:\n        z.extractall(root)"),
    ("    selected=next",'''    if CHECK_DATA and START:
        raise ValueError('Use CHECK_DATA in a separate runtime, or turn it off for START')
    selected=next'''),
    ("## Fit and export after release only\nThe draft manifest blocks this step even if START is changed. Start or resume from a fresh runtime with CHECK_DATA off. Use only trusted checkpoints. A failed image prevents scoring. Keep the last epoch and save the predictions before calculating metrics.","## GPU smoke test and optional development fit\nSMOKE runs one disposable epoch and reloads its checkpoint using only a handful of fitting photos. START runs that smoke test first, then begins the selected 50-epoch fit if it passes. Use a fresh runtime and CHECK_DATA off for a full run or resume."),
    ("""if START:
    if CHECK_DATA or manifest['released'] is not True:
        raise PermissionError('No fit allowed in this draft')
    from models import run
    metrics=run(root,RUN_ID,base,SHA,start=START,resume=RESUME)""","""if SMOKE or START:
    from smoke_test import smoke
    receipt=smoke(root,selected,SHA)
if START:
    from models import run
    metrics=run(root,RUN_ID,base,SHA,start=START,resume=RESUME,smoke_receipt=receipt)"""),
    ("assert not scope['START'] and not scope['CHECK_DATA']","assert not scope['START'] and not scope['CHECK_DATA'] and not scope['SMOKE']")
])
