import json,hashlib
from pathlib import Path
from PIL import Image,ImageOps

def letterbox(root,r):
    with Image.open(root/r['file']) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
    w,h=im.size
    assert (w,h)==(r['width'],r['height'])
    s=640/max(w,h)
    a,b=round(w*s),round(h*s)
    l,t=(640-a)//2,(640-b)//2
    out=Image.new('RGB',(640,640),(114,114,114))
    out.paste(im.resize((a,b),Image.Resampling.BILINEAR),(l,t))
    return out,(a/w,b/h,l,t)

def original(coords,tr,r):
    sx,sy,l,t=tr
    return [min(limit,max(0,(x-offset)/s)) for x,s,offset,limit in
            zip(coords,[sx,sy]*2,[l,t]*2,[r['width'],r['height']]*2)]

def prepare(root,arm):
    data=json.loads((root/'manifest.json').read_text())
    names=data['classes']
    dest=root/arm
    evaluation=[r for r in data['items'] if r['split']!='train']
    for split in ['train','valid']:
        rows=[r for r in data['items'] if r['split']==('train' if split=='train' else 'cal')
              and r['role'] in ['shared',arm+'_only']]
        rows.sort(key=lambda r:(r['role']!='shared',r['case']))
        assert len(rows)==(data['training_count'] if split=='train' else data['validation_count'])
        images,labels=(dest/d/split for d in ['images','labels'])
        for p in [images,labels]:
            p.mkdir(parents=True,exist_ok=True)
            if any(p.iterdir()):
                raise ValueError('Use a fresh extraction directory')
        coco=dict(images=[],annotations=[],categories=[dict(id=i,name=n,supercategory='defect') for i,n in enumerate(names)])
        for i,r in enumerate(rows,1):
            file=f'{i:05}.png'
            im,tr=letterbox(root,r)
            im.save(images/file,compress_level=1)
            coco['images'].append(dict(id=i,file_name=file,width=640,height=640,case=r['case']))
            sx,sy,l,t=tr
            lines=[]
            for ref in r['boxes']:
                x,y,u,v=ref
                a,b,w,h=l+sx*x,t+sy*y,(u-x)*sx,(v-y)*sy
                assert max(abs(q-z) for q,z in zip(original([a,b,a+w,b+h],tr,r),ref))<1e-5
                k=names.index(r['target'])
                lines.append(f'{k} {(a+w/2)/640:.10f} {(b+h/2)/640:.10f} {w/640:.10f} {h/640:.10f}')
                coco['annotations'].append(dict(id=len(coco['annotations'])+1,image_id=i,category_id=k,
                                                bbox=[a,b,w,h],area=w*h,iscrowd=0))
            (labels/Path(file).with_suffix('.txt')).write_text('\n'.join(lines))
        (images/'_annotations.coco.json').write_text(json.dumps(coco))
    (dest/'data.yaml').write_text(json.dumps(dict(path=str(dest),train='images/train',val='images/valid',names=names)))
    return dest,evaluation,names
