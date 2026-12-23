import csv,json,hashlib,io,zipfile,itertools
from pathlib import Path
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent
M=D.parent/'reconciliation_821m'
def read(name):
    with (M/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def area(b):return (b[2]-b[0])*(b[3]-b[1])
def screen():
    flags=read('archive_flags.csv')
    train={r['case']:r for r in read('fold_full_train.csv')}
    assert len(flags)==len(set(r['case'] for r in flags))==651
    assert {r['case'] for r in flags}=={k for k,r in train.items() if r['target'] in {'button_hike','color_defect','foreign_yarn'} and r['evidence']=='archive'}
    rows,boxes=[],[]
    z=zipfile.ZipFile(M/'Fabric_Detection_821M.zip')
    for n,f in enumerate(sorted(flags,key=lambda r:(r['target'],r['unit'],r['case']))):
        page,slot=divmod(n,60)
        if not slot: sheet=Image.new('RGB',(1320,1240),'#152329')
        r=train[f['case']]
        assert all(r[k]==v for k,v in f.items()) and r['role']=='train'
        raw=z.read('pool/'+r['case']+'.jpg')
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        im=Image.open(io.BytesIO(raw)).convert('RGB')
        assert im.size==(int(r['width']),int(r['height']))==(640,640)
        bs=json.loads(r['xyxy'])
        assert bs
        thumb=im.resize((107,107))
        d=ImageDraw.Draw(thumb)
        marks=set()
        for j,b in enumerate(bs):
            x,y,u,v=b
            assert 0<=x<u<=640 and 0<=y<v<=640
            d.rectangle([t*106/640 for t in b],outline='cyan')
            tags=[]
            if min(u-x,v-y)<8:tags.append('tiny')
            if min(x,y,640-u,640-v)==0:tags.append('edge')
            for k,a in enumerate(bs):
                if j==k:continue
                inter=max(0,min(u,a[2])-max(x,a[0]))*max(0,min(v,a[3])-max(y,a[1]))
                if a==b:tags.append('duplicate')
                elif inter>=area(b)-1e-6:tags.append('nested')
                elif inter/(area(a)+area(b)-inter)>=.5:tags.append('overlap')
            marks.update(tags)
            boxes.append(dict(case=r['case'],box=j+1,xyxy=json.dumps(b),flags=' '.join(sorted(set(tags)))))
        X,Y=slot%6*220,slot//6*124
        sheet.paste(thumb,(X,Y+15))
        ImageDraw.Draw(sheet).text((X,Y),f"{n+1}   {r['case']}   {len(bs)}",fill='white')
        # Enlarged crops in archive order
        cols=1 if len(bs)==1 else 2 if len(bs)<=4 else 3
        cell=108//cols
        for j,(x,y,u,v) in enumerate(bs):
            pad=max(6,.15*max(u-x,v-y))
            crop=im.crop((max(0,int(x-pad)),max(0,int(y-pad)),min(640,int(u+pad+1)),min(640,int(v+pad+1))))
            scale=min((cell-1)/crop.width,(cell-1)/crop.height)
            crop=crop.resize((max(1,round(scale*crop.width)),max(1,round(scale*crop.height))))
            sheet.paste(crop,(X+109+j%cols*cell,Y+15+j//cols*cell))
        if slot==59 or n==650:sheet.save(D/f'sheet{page+1:02}.jpg',quality=94)
        rows.append(dict(index=n+1,**f,boxes=len(bs),geometry=' '.join(sorted(marks))))
    write('geometry.csv',boxes)
    write('manifest.csv',rows)
if __name__=='__main__':screen()
