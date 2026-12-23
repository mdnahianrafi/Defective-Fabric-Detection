from screen import *
import base64,io
from PIL import Image
tpl=(S/'recovery/template.html').read_text(encoding='utf8')
tpl=tpl.replace('<option>Foreign yarn</option>','').replace('<option>Tear</option>','')
tpl=tpl.replace('Inspect the entire image.', 'Check the whole image for stains, holes, broken buttons and sewing errors. Use Other and notes for unrelated defects. Choose Uncertain if needed.')
tpl=tpl.replace('Partial reviews are welcome.', 'Export JSON before closing. Use Load JSON to resume this batch.')
tpl=tpl.replace('answers=data.answers;show(0)','answers=data.answers;show(Math.max(0,answers.findIndex(a=>!valid(a))))')
tpl=tpl.replace('Change type before drawing a different defect.', 'Draw one box per visible defect. Select No visible defect only after checking the whole image.')
records=rows(D/'queue.csv')
index=[]
for j in [0]:
    photos=[]
    for r in records:
        if r['case'] not in ('W156','W174') or r['status']!='unlabeled': continue
        raw=(base/r['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        with Image.open(io.BytesIO(raw)) as im:
            assert im.format=='JPEG' and im.getexif().get(274,1)==1
            im.load()
            w,h=im.size
        photos.append(dict(id=r['case'],width=w,height=h,sha256=r['sha256'],src='data:image/jpeg;base64,'+base64.b64encode(raw).decode()))
    if not photos:continue
    page=tpl.replace('8.6B','8.21 pending').replace('8_6b',f'8_21_pending')
    page=page.replace('__PHOTOS__',json.dumps(photos))
    name=f'REVIEW_pending.html'
    (D/name).write_text(page,encoding='utf8')
    index.append(dict(page=name,images=len(photos),export=f'step_8_21_pending_review.json'))
save('pending.csv',index)
print(index)
