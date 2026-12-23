
"""Native adapters. Only called after release and explicit start."""
import json, random, subprocess, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from dataset import letterbox,original
from metrics import evaluate

def faster(dest,out,seed,names,resume,epochs=50):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor
    model=fasterrcnn_resnet50_fpn_v2(weights='DEFAULT',min_size=640,max_size=640,
                                   box_score_thresh=.001,box_detections_per_img=100)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,len(names)+1)
    model.cuda()
    opt=torch.optim.SGD(model.parameters(),lr=.005,momentum=.9,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[35,45],gamma=.1)
    last=out/'last.pt'
    first=0
    if resume:
        state=torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        first=state['epoch']
        del state
    files=sorted((dest/'images/train').glob('*.png'))
    for epoch in range(first,epochs):
        model.train()
        torch.manual_seed(seed+epoch)
        order=random.Random(seed+epoch).sample(files,len(files))
        total=0.
        for start in range(0,len(order),4):
            opt.zero_grad(set_to_none=True)
            batch=order[start:start+4]
            for j in range(0,len(batch),2):
                images,targets=[],[]
                for f in batch[j:j+2]:
                    images.append(to_tensor(Image.open(f).convert('RGB')).cuda())
                    labels,boxes=[],[]
                    for line in (dest/'labels/train'/f.with_suffix('.txt').name).read_text().splitlines():
                        k,x,y,w,h=map(float,line.split())
                        labels.append(int(k)+1)
                        boxes.append([(x-w/2)*640,(y-h/2)*640,(x+w/2)*640,(y+h/2)*640])
                    targets.append(dict(boxes=torch.tensor(boxes,device='cuda',dtype=torch.float32).reshape(-1,4),
                                        labels=torch.tensor(labels,device='cuda',dtype=torch.int64)))
                loss=sum(model(images,targets).values())*len(images)/len(batch)
                if not torch.isfinite(loss):
                    raise ArithmeticError('Non-finite loss')
                loss.backward()
                total+=loss.item()
            opt.step()
        scheduler.step()
        torch.save(dict(epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(),loss_sum=total),out/'pending.pt')
        if last.exists():
            last.replace(out/'previous.pt')
        (out/'pending.pt').replace(last)
        print(epoch+1,total)
    model.load_state_dict(torch.load(last,map_location='cpu',weights_only=True)['model'])
    model.eval()
    def predict(im):
        p=model([to_tensor(im).cuda()])[0]
        return zip(p['boxes'].tolist(),p['scores'].tolist(),(p['labels']-1).tolist())
    return predict,last

def yolo(dest,out,seed,names,resume,epochs=50):
    from ultralytics import YOLO
    last=out/'fit/weights/last.pt'
    model=YOLO(str(last) if resume else 'yolo26n.pt')
    model.train(data=str(dest/'data.yaml'),epochs=epochs,imgsz=640,batch=4,nbs=4,seed=seed,
                device=0,workers=0,project=str(out),name='fit',exist_ok=True,resume=resume,
                optimizer='SGD',lr0=.01,patience=0,save=True,plots=False,cache=False,
                mosaic=0.,mixup=0.,fliplr=0.,scale=0.,translate=0.,hsv_h=0.,hsv_s=0.,hsv_v=0.)
    model=YOLO(str(last))
    assert [model.names[i] for i in range(len(model.names))]==names
    def predict(im):
        p=model.predict(im,imgsz=640,conf=.001,max_det=100,device=0,verbose=False)[0].boxes
        return zip(p.xyxy.tolist(),p.conf.tolist(),p.cls.int().tolist())
    return predict,last

def rf(dest,out,seed,names,resume,epochs=50):
    from rfdetr import RFDETRNano
    last=out/'last.ckpt'
    model=RFDETRNano(resolution=640,num_classes=len(names))
    model.train(dataset_dir=str(dest/'images'),dataset_file='roboflow',output_dir=str(out),
                epochs=epochs,seed=seed,batch_size=1,grad_accum_steps=4,num_workers=0,
                lr=.0001,lr_encoder=.00015,multi_scale=False,aug_config={},devices=1,
                accelerator='gpu',early_stopping=False,use_ema=False,run_test=False,
                tensorboard=False,checkpoint_interval=max(2, epochs),resume=str(last) if resume else None)
    model=RFDETRNano.from_checkpoint(str(last),trust_checkpoint=True)
    assert list(model.class_names)==names,model.class_names
    def predict(im):
        p=model.predict(im,threshold=.001)
        # For these zero-based categories, the extra slot is background.
        for xy, score, label in zip(p.xyxy.tolist(), p.confidence.tolist(), p.class_id.tolist()):
            if label != len(names):
                yield xy, score, label
    return predict,last

def run(root,run_id,drive,sha,start=False,resume=False,smoke_receipt=None):
    manifest=json.loads((root/'manifest.json').read_text())
    if not start or manifest.get('stage') != 'development_597' or smoke_receipt != (run_id, sha):
        raise PermissionError('Select START and pass the GPU smoke test for this run and bundle.')
    from dataset import prepare
    row=next(r for r in manifest['schedule'] if r['run_id']==run_id)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    out=drive/sha/run_id
    if (out/'complete.json').exists():
        raise FileExistsError('Complete run')
    dest,rows,names=prepare(root,row['arm'])
    out.mkdir(parents=True,exist_ok=True)
    if not resume and any(out.iterdir()):
        raise FileExistsError('Run folder contains files. Inspect it before continuing.')
    seed=int(row['seed'])
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    (out/('resume.txt' if resume else 'environment.txt')).write_text(
        torch.cuda.get_device_name()+'\n'+subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    predict,last={'YOLO26n':yolo,'RF_DETR_Nano':rf,'FasterRCNN_ResNet50_FPN_v2':faster}[row['model']](dest,out,seed,names,resume)
    preds={}
    with torch.inference_mode():
        for r in rows:
            im,tr=letterbox(root,r)
            result=[]
            for coords,score,k in predict(im):
                if not (0<=score<=1 and 0<=k<len(names) and np.isfinite(coords).all()):
                    raise ValueError(r['case'])
                xy=original(coords,tr,r)
                if xy[0]<xy[2] and xy[1]<xy[3] and score>=.001:
                    result.append(dict(xyxy=xy,score=score,label=names[k]))
            preds[r['case']]=sorted(result,key=lambda x:-x['score'])[:100]
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))
    metrics=evaluate(rows,preds,names)
    (out/'metrics.json').write_text(json.dumps(metrics,allow_nan=False))
    hashes={}
    for f in [last,out/'predictions.json',out/'metrics.json']:
        with f.open('rb') as stream:
            hashes[f.name]=hashlib.file_digest(stream,'sha256').hexdigest()
    (out/'complete.json').write_text(json.dumps(dict(run=run_id,hashes=hashes,inputs=sha)))
    return metrics

