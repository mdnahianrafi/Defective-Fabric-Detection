import sys,json,tempfile,zipfile,hashlib,csv
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'combined_816'))
from train import torch,ultralytics
from ultralytics.data import YOLODataset
from ultralytics.data.utils import check_det_dataset
import numpy as np
assert __debug__
torch.set_num_threads(4)
with tempfile.TemporaryDirectory(dir=D) as tmp:
    root=Path(tmp)
    with zipfile.ZipFile(D/'Fabric_Detection_821M.zip') as z:
        assert z.testzip() is None
        z.extractall(root)
    sys.path.insert(0,tmp)
    from prepare import prepare
    from metrics import evaluate,score,csv
    import within_source
    assert Path(within_source.__file__).parent == root
    within_source.self_test()
    from faster_data import FabricDataset
    print(ultralytics.__version__)
    for task in ['full',1,2,3]:
        p=prepare(task)
        fit=check_det_dataset(str(p/'data.yaml'))
        assert fit['train']==fit['val']
        meta=check_det_dataset(str(p/'evaluate.yaml'))
        for part in ['train','held']:
            sub=p/part
            with (root/f'fold_{task}_{part}.csv').open() as f:rows={r['case']:r for r in csv.DictReader(f)}
            coco=json.loads((sub/'_annotations.coco.json').read_bytes())
            assert [c['id'] for c in coco['categories']]==list(range(1,9))
            assert len(coco['annotations'])==sum(len(json.loads(r['xyxy'])) for r in rows.values())
            ds=FabricDataset(sub)
            yd=YOLODataset(img_path=meta['train' if part=='train' else 'val'],data=meta,augment=False,imgsz=640)
            assert len(ds)==len(yd)==len(rows)
            assert ds.classes[1:]==list(meta['names'].values())
            assert {Path(x).stem for x in yd.im_files}==set(rows)=={Path(r['file_name']).stem for r in ds.images}
            byid={Path(r['im_file']).stem:r for r in yd.labels}
            for j,im in enumerate(ds.images):
                case=Path(im['file_name']).stem
                r=rows[case]
                assert hashlib.sha256((sub/im['file_name']).read_bytes()).hexdigest()==r['sha256']
                image,target=ds[j]
                w,h=im['width'],im['height']
                assert tuple(image.shape)==(3,h,w)
                refs=np.asarray(json.loads(r['xyxy'])).reshape(-1,4)
                assert np.allclose(target['boxes'].numpy(),refs,atol=.001,rtol=0)
                assert [ds.classes[v] for v in target['labels']]==[r['target']]*len(refs)
                label=byid[case]
                assert np.array_equal(label['cls'].flatten()+1,target['labels'].numpy())
                cx,cy,bw,bh=label['bboxes'].T
                coords=np.stack([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],axis=1)
                assert np.allclose(coords,refs,atol=.001,rtol=0)
            assert yd[0]['img'].shape==(3,640,640)
            print('PASS',task,part,len(ds),flush=True)

