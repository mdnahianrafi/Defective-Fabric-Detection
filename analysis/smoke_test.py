
"""Exercise the training adapter on a disposable subset of fitting photos."""
import json
import shutil
import tempfile
from pathlib import Path

from dataset import letterbox, prepare


def subset(items, arm, classes):
    fitting = sorted(
        (r for r in items if r['split'] == 'train' and r['role'] in ('shared',arm+'_only')),
        key=lambda r:r['case']
    )
    train = [next(r for r in fitting if r['target']==name) for name in classes]
    train.extend([r for r in fitting if r['target']=='background'][:4])
    used = {r['component'] for r in train}
    hold = [next(r for r in fitting if r['target']==name and r['component'] not in used)
            for name in ('background','visible_stain')]
    assert len(train)==12 and len(hold)==2
    return [dict(r,split='train') for r in train]+[dict(r,split='cal') for r in hold]


def smoke(root, run, sha):
    import numpy as np
    import random
    import torch
    from models import faster, rf, yolo

    if not torch.cuda.is_available():
        raise RuntimeError('Select a Colab GPU runtime before running the smoke test.')
    manifest=json.loads((root/'manifest.json').read_text())
    items=subset(manifest['items'],run['arm'],manifest['classes'])
    adapter={'YOLO26n':yolo,'FasterRCNN_ResNet50_FPN_v2':faster,'RF_DETR_Nano':rf}[run['model']]
    seed=int(run['seed'])
    with tempfile.TemporaryDirectory(prefix='study3_gpu_check_') as folder:
        temp=Path(folder)
        for r in items:
            dest=temp/r['file']
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(root/r['file'],dest)
        (temp/'manifest.json').write_text(json.dumps(dict(
            classes=manifest['classes'],items=items,training_count=12,validation_count=2)))
        dest,validation,names=prepare(temp,run['arm'])
        output=temp/'smoke_output'
        output.mkdir()
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        predict,checkpoint=adapter(dest,output,seed,names,False,epochs=1)
        assert checkpoint.is_file() and checkpoint.stat().st_size>0
        with torch.inference_mode():
            for r in validation:
                im,_=letterbox(temp,r)
                for xy,score,label in predict(im):
                    if not (np.isfinite(xy).all() and 0<=score<=1 and 0<=label<len(names)):
                        raise ValueError(f"Invalid {run['model']} prediction for {r['case']}: box={xy}, score={score}, class_id={label}")
    torch.cuda.empty_cache()
    print('GPU smoke test passed on fitting photos. Disposable weights removed.')
    return run['run_id'],sha


