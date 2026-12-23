"""Replay only the seven validation photos with the original final weights."""
import csv
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from audit_return import ARCHIVE, ROOT, audit
from metrics import assess

sys.path.insert(0, str(ROOT / '.runtime'))
os.environ['YOLO_OFFLINE'] = 'true'
os.environ['YOLO_CONFIG_DIR'] = str(ROOT / '.runtime')
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.detect.predict import DetectionPredictor

OUT = ROOT / 'trace_810'
trace = {}


def capture(key, shape, original, raw, native, gain, pad):
    h,w = original[:2]
    x,y = pad
    projected = (raw[:,:4].clone() - raw.new_tensor([x,y,x,y])) / gain
    clipped = projected.clone()
    clipped[:,0::2].clamp_(0,w)
    clipped[:,1::2].clamp_(0,h)
    error = (clipped-native[:,:4]).abs().max().item()
    assert error < .01, (key,error)
    trace[key] = dict(shape=list(shape),original=[h,w],gain=gain,pad=list(pad),
                      error=error,raw=raw.tolist(),projected=projected.tolist(),native=native.tolist())


class ExportTrace(DetectionPredictor):
    def construct_result(self, pred, img, orig_img, img_path):
        raw = pred.clone()
        result = super().construct_result(pred,img,orig_img,img_path)
        height,width = img.shape[2:]
        h,w = orig_img.shape[:2]
        gain = min(height/h,width/w)
        pad = (round((width-w*gain)/2-.1),round((height-h*gain)/2-.1))
        capture(Path(img_path).stem,(height,width),(h,w),raw,result.boxes.data,gain,pad)
        return result


class ValidationTrace(DetectionValidator):
    def update_metrics(self,preds,batch):
        for pred, target in zip(preds,self._prepare_batch(batch)):
            key = Path(target['im_file']).stem
            raw = torch.cat([pred['bboxes'],pred['conf'][:,None],pred['cls'][:,None]],1)
            native = raw.clone()
            native[:,:4] = self.scale_preds(pred,target)['bboxes']
            ratio,pad = target['ratio_pad']
            capture(key,batch['img'].shape[2:],target['ori_shape'],raw,native,ratio[0],pad)
            trace[key]['input_refs'] = target['bboxes'].tolist()
            trace[key]['trainer_hits'] = [i for i, hit in enumerate(self._process_batch(pred,target)['tp'][:,0],1) if hit]
        super().update_metrics(preds,batch)


def replay(tmp):
    audit()
    assert ultralytics.__version__ == '8.4.236'
    pilot = ROOT.parent/'pilot_02'
    rows = list(csv.DictReader((pilot/'manifest.csv').read_text().splitlines()))
    with ZipFile(ARCHIVE) as z:
        weights = tmp/'last.pt'
        weights.write_bytes(z.read('stain30/weights/last.pt'))
        env = json.loads(z.read('environment.json'))
        assert hashlib.sha256(weights.read_bytes()).hexdigest()==env['last_sha256']
    with ZipFile(pilot/'pathirana_pilot_02.zip') as z:
        for r in rows:
            if r['split']=='val':
                for kind,ext in [('images','jpg'),('labels','txt')]:
                    z.extract(f"{kind}/val/{r['case']}.{ext}",tmp)
    data = tmp/'data.yaml'
    data.write_text(f"path: {tmp.as_posix()}\ntrain: images/unused\nval: images/val\nnames: [visible_stain]\n")
    torch.set_num_threads(4)
    opts = dict(imgsz=640,device='cpu',workers=0,plots=False,verbose=False,save=False,
                conf=.001,project=str(tmp))
    OUT.mkdir(exist_ok=True)
    for mode in ('export','square300','validation'):
        trace.clear()
        model = YOLO(str(weights))
        if mode!='validation':
            for path in sorted((tmp/'images/val').glob('*.jpg')):
                model.predict(str(path),rect=False,max_det=100 if mode=='export' else 300,
                              predictor=ExportTrace,**opts)
        else:
            result = model.val(validator=ValidationTrace,data=str(data),rect=True,batch=8,max_det=300,**opts)
            (OUT/'validation_metrics.json').write_text(json.dumps(result.results_dict,indent=2))
            print(result.results_dict)
        stats = assess({k:v['native'] for k,v in trace.items()},rows)
        print(mode,[(k,t['shape'],len(t['raw']),t.get('trainer_hits')) for k,t in trace.items()])
        print(stats['invalid'],stats['hits_floor'])
        (OUT/f'{mode}.json').write_text(json.dumps(trace,allow_nan=False))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        replay(Path(folder))
