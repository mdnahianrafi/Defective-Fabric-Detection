from screen import D,base,rows,cases,save,hashlib,json
from PIL import Image,ImageDraw
data=json.loads((D/'step_8_21f_review.json').read_bytes())
assert data['step']=='8.21F' and len(data['answers'])==4
key={r['case']:r for r in rows(D/'key.csv')}
out=[]
for a in data['answers']:
    k=a['id']
    r=key.pop(k)
    p=base/r['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256']==r['sha256']
    assert all(c['sha256']!=a['sha256'] for c in cases.values() if c['case']!=k)
    im=Image.open(p).convert('RGB')
    assert im.size==(a['width'],a['height'])
    assert a['decision']==('Visible defects' if a['boxes'] else 'No visible defect')
    # Reviewer clarification, 2026-12-16. Preserve the original export.
    if k=='F0200':
        assert a['boxes']==[{'type':'Stain','xyxy':[225,302,384,395]}]
        a['boxes'][0]['type']='Sewing error'
    # Reviewer confirmed two holes. Use individual archive boxes for this exact file.
    if k=='F1017':
        assert p.name=='IMG_8462_jpeg.rf.0942ac04a2bf46c8d3fd7493abdd9010.jpg'
        assert a['boxes']==[{'type':'Hole','xyxy':[372,339,440,451]}]
        a['boxes']=[dict(type='Hole',xyxy=box) for box in
                    ([371,350,423,393],[400,424,441.5,451.5])]
    for b in a['boxes']:
        x,y,u,v=b['xyxy']
        assert 0<=x<u<=im.width and 0<=y<v<=im.height
        ImageDraw.Draw(im).rectangle((x,y,u,v),outline='red',width=2)
    im.thumbnail((400,400))
    im.save(D/(k+'.jpg'))
    out.append(dict(case=k,sha256=a['sha256'],group=r['group'],pilot=r['prior_pilot'],decision=a['decision'],boxes=json.dumps(a['boxes']),release='hold'))
assert not key
save('reconciled.csv',out)
print('PASS',len(out))



