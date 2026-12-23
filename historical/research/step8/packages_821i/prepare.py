"""Materialize a single fold from the portable package."""
from pathlib import Path
import csv,hashlib,json,os,shutil,sys
root=Path(__file__).resolve().parent
names=['broken_button','hole','sewing_error','visible_stain']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(i):
    if not __debug__ or str(i) not in ('1','2','3'):raise ValueError('Use python prepare.py 1, 2 or 3 with assertions enabled')
    for n,h in json.loads((root/'checksums.json').read_bytes()).items():assert sha(root/n)==h,n
    dest=root/f'fold_{i}'
    dest.mkdir(exist_ok=False)
    for role,count in [('train',142),('held',71)]:
        sub=dest/role
        for d in ['images','labels']:(sub/d).mkdir(parents=True)
        with (root/f'fold_{i}_{role}.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==count
        imgs,anns=[],[]
        for j,r in enumerate(rows,1):
            k=r['case']
            assert r['role']==role and (r['held_fold']==str(i))==(role=='held')
            src=root/'pool'/(k+'.jpg')
            assert sha(src)==r['sha256']
            try:os.link(src,sub/'images'/src.name)
            except OSError:shutil.copyfile(src,sub/'images'/src.name)
            w,h=int(r['width']),int(r['height'])
            imgs.append(dict(id=j,file_name='images/'+src.name,width=w,height=h))
            lines=[]
            for x,y,u,v in json.loads(r['xyxy']):
                c=names.index(r['target'])
                vals=((x+u)/(2*w),(y+v)/(2*h),(u-x)/w,(v-y)/h)
                lines.append(str(c)+' '+' '.join(f'{b:.12f}' for b in vals)+'\n')
                anns.append(dict(id=len(anns)+1,image_id=j,category_id=c+1,bbox=[x,y,u-x,v-y],area=(u-x)*(v-y),iscrowd=0,segmentation=[]))
            (sub/'labels'/(k+'.txt')).write_text(''.join(lines))
        categories=[dict(id=c+1,name=n,supercategory='defect') for c,n in enumerate(names)]
        (sub/'_annotations.coco.json').write_text(json.dumps(dict(info={},licenses=[],images=imgs,annotations=anns,categories=categories)))
    # The training API requires val. Only training images are exposed during fitting.
    (dest/'data.yaml').write_text('train: train/images\nval: train/images\nnames: '+json.dumps(names)+'\n')
    (dest/'evaluate.yaml').write_text('train: train/images\nval: held/images\nnames: '+json.dumps(names)+'\n')
    return dest
if __name__=='__main__':print(prepare(sys.argv[1]))
