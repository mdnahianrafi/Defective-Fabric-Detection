"""Build a self-contained review page with unmodified validation JPEGs and switchable box overlays."""
import base64
import csv
import json
from zipfile import ZipFile
from check_validation import HERE, DATA, PRED, corners, rows


def original(path):
    return 'data:image/jpeg;base64,' + base64.b64encode(data.read(path)).decode()


def box(r, style):
    x,y,u,v = corners(r)
    return f'<rect class="{style}" x="{x*640}" y="{y*640}" width="{(u-x)*640}" height="{(v-y)*640}"/>'


def pair(v,t):
    cells = []
    for split,i in [('validation',v),('shared',t)]:
        k = next(a['sha256'] for a in assignments[split] if f'IMG_{i}_' in a['path'])
        url = original('images/'+('val' if split=='validation' else 'train')+'/'+k+'.jpg')
        cells.append(f'<figure><img src="{url}" alt="IMG {i}"><figcaption>{split.title()} · IMG {i}</figcaption></figure>')
    return '<section class="pair">'+''.join(cells)+'</section>'


html = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Broken-button validation · Pilot 01</title>
<style>
body{font:16px/1.5 system-ui;color:#132f40;background:#f6f8f8;max-width:1150px;margin:auto;padding:20px}
h1,h2{line-height:1.2}h2{margin-top:38px}p{max-width:78ch}nav{position:sticky;top:0;background:#fff;padding:12px;border-bottom:1px solid #bbb;z-index:1}
label{margin-right:1em;display:inline-block}input{accent-color:#174368}a{color:#00576b}
.grid,.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:20px}figure{margin:0 0 16px}figcaption{padding-top:5px}
svg,img{width:100%;display:block}rect{fill:none;stroke-width:4}.ref{stroke:#40ffcd}.pred{stroke:#ff9e21;stroke-dasharray:10 5}
.hide-ref .ref,.hide-pred .pred{display:none}b{display:block}small{color:#425e6b}
</style><header>FABRIC DEFECT DETECTION &nbsp; / &nbsp; STEP 8 &nbsp; / &nbsp; PILOT 01</header>
<h1>Where did the model place the button?</h1>
<p>All eight labeled broken buttons localized at IoU ≥ 0.50. All eight scores fell below 0.05. Two other images exceeded that score. The other 46 photos carry different defect labels and are not verified clean controls.</p>
<nav><label><input type="checkbox" checked onchange="document.body.classList.toggle('hide-ref',!this.checked)">Mint solid · source label</label>
<label><input type="checkbox" checked onchange="document.body.classList.toggle('hide-pred',!this.checked)">Orange dashed · top broken-button prediction</label>
<a href="#pairs">Compare related scenes</a></nav>
<p>Each section is ordered by the model’s top score. Only the highest scoring button box is shown. Counts include all exported button boxes at the 0.001 diagnostic floor.</p>
<h2>Broken buttons · 8 images</h2><section class="grid">''']
assignments = json.loads((HERE.parent/'assignments.json').read_bytes())
with ZipFile(DATA) as data, ZipFile(PRED) as pred, (HERE/'validation_scores.csv').open() as f:
    for i,rec in enumerate(csv.DictReader(f)):
        if i==8:
            html.append('</section><h2>Other defect labels · 46 images</h2><section class="grid">')
        k=rec['sha256']
        url=original('images/val/'+k+'.jpg')
        refs=rows(data,'labels/val/'+k+'.txt')
        top=max(rows(pred,'broken_button_validation/labels/'+k+'.txt'),key=lambda r:r[5])
        overlays=''.join(box(r,'ref') for r in refs)+box(top,'pred')
        label=rec['label'].replace('_',' ')
        extra=f" · IoU {float(rec['button_iou']):.3f}" if i<8 else ''
        html.append(f'''<figure><svg viewBox="0 0 640 640"><image href="{url}" width="640" height="640"/>{overlays}</svg>
<figcaption><b>{label} · {rec['source'].split('_')[1]}</b>Score {top[5]:.5f}{extra} <small>· {rec['predictions']} boxes</small></figcaption></figure>''')
    html.append('''</section><h2 id="pairs">Training and validation scene review</h2>
<p>These are the three strongest local feature matches among 240 comparisons. Similar details alone cannot establish that the photographs show the same garment.</p>
<h3>7982 and 7984 · Similar dark button damage and seam</h3>''')
    html.append(pair('7982','7984'))
    html.append('<h3>8268 and 7936 · Repeated trim with different button appearance</h3>')
    html.append(pair('8268','7936'))
    html.append('<h3>7938 and 7939 · Similar pale button fragment, seam and folds</h3>')
    html.append(pair('7938','7939'))
(HERE/'validation_gallery.html').write_text('\n'.join(html)+'</html>',encoding='utf8')
