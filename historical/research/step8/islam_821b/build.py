import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'split_821'))
from screen import S,base,inv,rows,save,hashlib,json
D=Path(__file__).resolve().parent
R=S.parent
import base64,io
from PIL import Image
tpl=(S/'recovery/template.html').read_text(encoding='utf8')
tpl=tpl.replace('<option>Foreign yarn</option>','').replace('<option>Tear</option>','')
tpl=tpl.replace('Inspect the entire image.', 'Check the whole image for stains, holes, broken buttons and sewing errors. Use Other and notes for unrelated defects. Choose Uncertain if needed.')
tpl=tpl.replace('Partial reviews are welcome.', 'Export JSON before closing. Use Load JSON to resume this batch.')
tpl=tpl.replace('answers=data.answers;show(0)','answers=data.answers;show(Math.max(0,answers.findIndex(a=>!valid(a))))')
tpl=tpl.replace('Change type before drawing a different defect.', 'Draw one box per visible defect. Select No visible defect only after checking the whole image.')

geo=rows(D/'geometry.csv')
assert len(geo)==22011
eligible={e['group'] for e in geo}
for e in geo:
    if int(e['inliers'])>=6:eligible.difference_update([e['group'],e['other']])
eligible.difference_update(e['group'] for e in rows(D/'links.csv'))
files={r['path']:r for r in rows(D/'files.csv')}
groups={r['group']:r for r in rows(D/'groups.csv')}
assert len(eligible)==35
records=[]
for i,g in enumerate(sorted(eligible,key=lambda g:hashlib.sha256(('821b|'+g).encode()).digest())):
    p=groups[g]['representative']
    r=files[p]
    assert r['marked_augmentation']=='0' and not r['pilot_group'] and not r['release_group']
    assert inv[p]['status']=='similarity hold'
    records.append(dict(case=f'I{i+1:02}',batch=1+i//18,status='unlabeled',**r))
save(D/'blind_key.csv',records)
from collections import Counter
print(Counter(r['source_labels'] for r in records))
print([(r['case'],r['family']) for r in records])
index=[]
for j in range(1,3):
    photos=[]
    for r in records:
        if int(r['batch'])!=j or r['status']!='unlabeled': continue
        raw=(base/r['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        with Image.open(io.BytesIO(raw)) as im:
            assert im.format=='JPEG' and im.getexif().get(274,1)==1
            im.load()
            w,h=im.size
        photos.append(dict(id=r['case'],width=w,height=h,sha256=r['sha256'],src='data:image/jpeg;base64,'+base64.b64encode(raw).decode()))
    if not photos:continue
    page=tpl.replace('8.6B',f'8.21B batch {j:02}').replace('8_6b',f'8_21b_{j:02}')
    page=page.replace('__PHOTOS__',json.dumps(photos))
    name=f'REVIEW_{j:02}.html'
    (D/name).write_text(page,encoding='utf8')
    index.append(dict(page=name,images=len(photos),export=f'step_8_21b_{j:02}_review.json'))
save(D/'batches.csv',index)
print(index)

