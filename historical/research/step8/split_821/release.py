"""Versioned development split. Does not train models or modify source records."""
from screen import D,S,R,A,base,ref,inv,rows,save
import hashlib,json,zipfile,io
from PIL import Image
from collections import Counter
if not __debug__: raise RuntimeError('Assertions required')
out=D/'release_1'
out.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(v):return json.dumps(v,indent=2,allow_nan=False).encode()
def keep(name,b):
    p=out/name
    if p.exists():assert p.read_bytes()==b, f'Use new version for changes to {name}'
    else:p.write_bytes(b)
def write(z,n,b):
    z.writestr(zipfile.ZipInfo(n,(2026,12,15,0,0,0)),b,compress_type=zipfile.ZIP_STORED if n.endswith('.jpg') else zipfile.ZIP_DEFLATED)
protocol=json.loads((R/'methodology/multiclass_v1/protocol.json').read_bytes())
seed=protocol['development']['candidate_seeds'][0]
names=['broken_button','hole','sewing_error','visible_stain']
for n,h in json.loads((D/'snapshot.json').read_bytes()).items():assert sha((D/n).read_bytes())==h
original=rows(D/'proposal.csv')
coverage={r['case']:r for r in rows(S/'review_815/reviewed_coverage.csv')}
early={r['case']:r for r in rows(S/'completeness_814/coverage.csv')}
for r in original:
    if r['role']=='train' and not r['case'].startswith('Q'):
        c=coverage[r['case']]
        assert c['disposition']=='development candidate' and c['target']==r['target'] and int(c['accepted_boxes'])==len(json.loads(r['xyxy']))
        if c['evidence']!='Correct':
            assert all(early[r['case']][n] in ('verified absent','present and complete') for n in names)
new=rows(D/'reviewed_198.csv')
assert len(new)==198
for r in new:
    boxes=json.loads(r['boxes'])
    assert all(b['type']=='Stain' for b in boxes)
    assert r['decision']==('Visible defects' if boxes else 'No visible defect')
    assert r['status']=='reviewed unassigned' or r['case']=='W038'
    r.update(role='hold' if r['case']=='W038' else 'train',unit=r['group'],
        target='visible_stain' if boxes else 'no visible target',xyxy=json.dumps([b['xyxy'] for b in boxes]),
        reason='unconfirmed small box' if r['case']=='W038' else 'stratified new Pathirana groups')
for target in ['visible_stain','no visible target']:
    pool=[r for r in new if r['target']==target and r['role']=='train']
    pool.sort(key=lambda r:sha(f"{seed}|{r['group']}".encode()))
    for r in pool[:round(.2*len(pool))]: r['role']='valid'
allrows=original+new
assert len(allrows)==313
for f in ('sha256','path','case'):assert len({r[f] for r in allrows})==313
bycase={r['case']:r for r in allrows}
pixels={r['path']:r['pixel_sha256'] for r in rows(R/'step2/provisional_groups.csv')}
for f in ('group','unit','pixel'):
    assigned={}
    for r in allrows:
        key=pixels[r['path']] if f=='pixel' else r[f]
        assert assigned.setdefault(key,r['role'])==r['role']
for e in rows(D/'inspect.csv'):
    if e['a'] in bycase and e['b'] in bycase:assert bycase[e['a']]['role']==bycase[e['b']]['role']
roles={r['group']:r['role'] for r in allrows}
for e in rows(A/'similarity.csv'):
    if e['left'] in roles and e['right'] in roles:assert roles[e['left']]==roles[e['right']]
active=[r for r in allrows if r['role'] in ('train','valid')]
assert Counter(r['role'] for r in active)=={'train':230,'valid':39}
ex=ref['fit_and_tuning_exclusions']
for r in active:
    i=inv[r['path']]
    assert i['sha256']==r['sha256'] and i['group']==r['group']
    assert i['status'] not in ('protected','paired reserve') and i['links_reserved']=='0'
    assert r['group'] not in ex['groups'] and r['path'] not in ex['local_paths'] and r['sha256'] not in ex['exact_image_sha256']
    assert i['prior_pilot']!='validation'
    if r['role']=='valid':assert i['linked_groups']=='0' and not i['prior_pilot']
    assert r['target'] in names+['no visible target']
    assert bool(json.loads(r['xyxy']))==(r['target'] in names)
keep('allocation.json',encode([{k:r[k] for k in original[0]} for r in allrows]))
for task,classes in [('four_class',names),('stain',['visible_stain'])]:
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        write(z,'data.yaml',('train: train/images\nval: valid/images\nnames: '+json.dumps(classes)+'\n').encode())
        for split in ('train','valid'):
            images,anns=[],[]
            group=sorted([r for r in active if r['role']==split and (task=='four_class' or r['source']=='Pathirana')],key=lambda r:r['case'])
            for j,r in enumerate(group,1):
                k=r['case']
                raw=(base/r['path']).read_bytes()
                assert sha(raw)==r['sha256']
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    w,h=im.size
                    assert im.format=='JPEG' and im.getexif().get(274,1)==1
                    assert (w,h)==(int(r['width']),int(r['height']))
                name='images/'+k+'.jpg'
                write(z,split+'/'+name,raw)
                images.append(dict(id=j,file_name=name,width=w,height=h))
                lines=[]
                for x,y,X,Y in json.loads(r['xyxy']):
                    assert 0<=x<X<=w and 0<=y<Y<=h
                    c=classes.index(r['target'])
                    lines.append(f'{c} {(X+x)/(2*w)} {(Y+y)/(2*h)} {(X-x)/w} {(Y-y)/h}\n')
                    anns.append(dict(id=len(anns)+1,image_id=j,category_id=c+1,bbox=[x,y,X-x,Y-y],area=(X-x)*(Y-y),iscrowd=0))
                write(z,split+'/labels/'+k+'.txt',''.join(lines).encode())
            cats=[dict(id=i+1,name=n,supercategory='defect') for i,n in enumerate(classes)]
            write(z,split+'/_annotations.coco.json',encode(dict(info={},licenses=[],images=images,annotations=anns,categories=cats)))
            print(task,split,len(images),len(anns),len({r['unit'] for r in group}),Counter(r['target'] for r in group),Counter(b['category_id'] for b in anns))
    keep(task+'.zip',buf.getvalue())
keep('checksums.json',encode({n:sha((out/n).read_bytes()) for n in ['allocation.json','four_class.zip','stain.zip']}))

