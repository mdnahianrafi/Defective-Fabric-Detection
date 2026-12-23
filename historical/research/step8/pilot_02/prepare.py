"""Build a single-class Pathirana development pilot. No model execution."""
import csv, hashlib, json, sys, zipfile
from pathlib import Path
from itertools import combinations
from collections import Counter
from PIL import Image, ImageOps, ImageDraw
D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
sys.path.insert(0,str(S))
from similarity import orientations
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(b):
    return hashlib.sha256(b).hexdigest()
def save(name,data):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
if not __debug__:
    raise RuntimeError('Enable checks')
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock.read_bytes())==read(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref=read(lock)
e=ref['fit_and_tuning_exclusions']
base=R.parent/ref['source_roots']['local_dataset']
inv={x['path']:x for x in rows(R/'step2/provisional_groups.csv')}
features={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
assert len(inv)==len(features)==5928
opts={x['case']:x for x in rows(S/'reconciliation_c/updated_options.csv')}
scenario=rows(S/'consolidation_h/stain_scenario.csv')
assert len(scenario)==len({x['group'] for x in scenario})==40
old=read(S/'reconciliation/evidence.json')['review']
reviews={x['id']:x for p in ['recovery/step_8_6b_review.json','reconciliation_c/step_8_6c_review.json'] for x in read(S/p)['answers']}
views={}
flags=[]
for row in scenario:
    k=row['case']
    p=opts[k]['path']
    assert row['group']==opts[k]['group'] and row['label']==opts[k]['label']
    assert row['group'] not in e['groups'] and p not in e['local_paths']
    assert inv[p]['sha256'] not in e['exact_image_sha256']
    assert inv[p]['folder'] in ('stain','defect_free')
    assert sha((base/p).read_bytes())==inv[p]['sha256']
    h=views[k]=orientations(base/p)
    assert h[0]==features[p]
    for q,d in features.items():
        if p==q:continue
        assert inv[p]['pixel_sha256']!=inv[q]['pixel_sha256']
        if inv[q]['folder'] in ('stain','defect_free') and q not in e['local_paths']:continue
        distance=min((v^d).bit_count() for v in h)
        if distance<=12:
            flags.append(dict(case=k,other_folder=inv[q]['folder'],other_sha256=inv[q]['sha256'],protected=q in e['local_paths'],distance=distance))
for a,b in combinations(views,2):
    assert min((u^v).bit_count() for u in views[a] for v in views[b])>12
hold={x['case'] for x in flags}
assert hold=={'B07','C03','C09','R0164'}
save('similarity_flags.csv',flags)
# Incomplete extent at the lower edge in the geometry preview.
hold.add('R0025')
records=[]
files={}
qa=[]
for row in scenario:
    k=row['case']
    p=opts[k]['path']
    role='hold' if k in hold else {'train':'train','validation':'val'}[row['scenario']]
    with Image.open(base/p) as img:
        assert img.format=='JPEG' and img.getexif().get(274,1)==1
        im=img.convert('RGB')
    w,h=im.size
    if k.startswith('R'):
        a=old[k[1:]]
        assert a['group']==row['group'] and a['path']==p and a['ambiguous']=='no'
        assert all(b[0]=='stain_candidate' for b in a['human'])
        boxes=[b[1:] for b in a['human']]
        assert boxes or a['verdict']=='no_visible_defect'
    else:
        a=reviews[k]
        assert a['sha256']==inv[p]['sha256'] and (w,h)==(a['width'],a['height'])
        assert all(b['type']=='Stain' for b in a['boxes'])
        boxes=[b['xyxy'] for b in a['boxes']]
        assert a['decision']==('Visible defects' if boxes else 'No visible defect')
    assert bool(boxes)==(row['label']=='stain_candidate')
    lines=[]
    scale=640/max(w,h)
    sizes=[]
    canvas=ImageOps.pad(im,(640,640),method=Image.Resampling.BILINEAR,color=(114,114,114))
    draw=ImageDraw.Draw(canvas)
    dx,dy=(640-w*scale)/2,(640-h*scale)/2
    for x,y,r,b in boxes:
        assert 0<=x<r<=w and 0<=y<b<=h
        values=[(x+r)/(2*w),(y+b)/(2*h),(r-x)/w,(b-y)/h]
        lines.append('0 '+' '.join(f'{v:.9f}' for v in values)+'\n')
        sizes.append(min(r-x,b-y)*scale)
        draw.rectangle((dx+x*scale,dy+y*scale,dx+r*scale,dy+b*scale),outline='#ff6800',width=2)
    qa.append((k,role,canvas))
    if role=='hold':
        continue
    files[f'images/{role}/{k}.jpg']=(base/p).read_bytes()
    files[f'labels/{role}/{k}.txt']=''.join(lines).encode()
    records.append(dict(case=k,split=role,group=row['group'],sha256=inv[p]['sha256'],width=w,height=h,
                        boxes=len(boxes),min_side_640=round(min(sizes),2) if sizes else '',xyxy=json.dumps(boxes)))
save('manifest.csv',records)
files['manifest.csv']=(D/'manifest.csv').read_bytes()
files['data.yaml']=b'path: /content/pathirana_pilot_02\ntrain: images/train\nval: images/val\nnames:\n  0: visible_stain\n'
for i in range(0,len(qa),20):
    sheet=Image.new('RGB',(1200,5*324),'white')
    for j,(k,role,canvas) in enumerate(qa[i:i+20]):
        x,y=j%4*300,j//4*324
        sheet.paste(canvas.resize((298,298)),(x,y))
        ImageDraw.Draw(sheet).text((x+8,y+299),k+' '+role,fill='black')
    sheet.save(D/f'geometry_{i//20+1}.jpg',quality=92)
files['checksums.json']=json.dumps({p:sha(data) for p,data in files.items()},sort_keys=True).encode()
z=D/'pathirana_pilot_02.zip'
with zipfile.ZipFile(z,'w') as out:
    for p,data in sorted(files.items()):
        out.writestr(zipfile.ZipInfo(p),data)
print(sha(z.read_bytes()),Counter((x['split'],bool(x['boxes'])) for x in records),sum(x['boxes'] for x in records))

