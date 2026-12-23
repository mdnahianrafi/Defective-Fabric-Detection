"""Produce a blinded review without assigning photos or using predictions."""
import base64,csv,hashlib,json,io
from pathlib import Path
from PIL import Image

D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
if not __debug__:
    raise RuntimeError('Enable assertions')
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert hashlib.sha256(lock.read_bytes()).hexdigest()==json.loads((R/'methodology/multiclass_v1/protocol.json').read_bytes())['reference_sha256']
ref=json.loads(lock.read_bytes())
base=R.parent/ref['source_roots']['local_dataset']
with (D/'candidate_inventory.csv').open() as f:
    data=sorted(csv.DictReader(f),key=lambda r:r['order'])
selected=[r for folder in ('stain','defect_free') for r in [x for x in data if x['folder_hint']==folder][:14]]
assert len(selected)==len({r['unit'] for r in selected})==28
selected.sort(key=lambda r:hashlib.sha256(('blind-817|'+r['unit']).encode()).digest())
photos=[]
for j,r in enumerate(selected,1):
    assert r['path'] not in ref['fit_and_tuning_exclusions']['local_paths']
    raw=(base/r['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['sha256']
    with Image.open(io.BytesIO(raw)) as im:
        assert im.format=='JPEG' and im.getexif().get(274,1)==1
        im.load()
        w,h=im.size
    r['id']=f'P{j:02}'
    photos.append(dict(id=r['id'],width=w,height=h,sha256=r['sha256'],
                       src='data:image/jpeg;base64,'+base64.b64encode(raw).decode()))
with (D/'review_key.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(selected[0]))
    writer.writeheader()
    writer.writerows(selected)
html=(S/'recovery/template.html').read_text(encoding='utf8')
html=html.replace('8.6B','8.17').replace('8_6b','8_17').replace('<option>Foreign yarn</option>','').replace('<option>Tear</option>','')
html=html.replace('Inspect the entire image.', 'Inspect the whole photo for stains, holes, broken buttons and sewing errors. Use Other for an unrelated defect. Mark Uncertain when you cannot decide.').replace('Partial reviews are welcome.', 'Next keeps your work in this tab. Export JSON to save it. No previous boxes need copying.')
html=html.replace('img.onload=()=>{paint();','img.onload=()=>{if(!img.naturalWidth)return;paint();')
html=html.replace('answers=data.answers;show(0)','answers=data.answers;show(Math.max(0,answers.findIndex(a=>!valid(a))))')
html=html.replace('Change type before drawing a different defect.', 'Drawing sets Visible defects automatically. If you see none, select No visible defect. Use Next to continue.')
(D/'REVIEW.html').write_text(html.replace('__PHOTOS__',json.dumps(photos)),encoding='utf8')
print('Embedded',len(photos))
