"""Portable side-by-side inspection of the three pilot variants, original pixels only."""
import base64
import json
from pathlib import Path

D=Path(__file__).resolve().parent
base=D.parents[2]/'Dataset Images/Dataset_for_Model'
data=json.loads((D/'registration.json').read_text())
choices=json.loads((D.parent/'reconciliation/step_8_6_review.json').read_text())['answers']
page=['''<!doctype html><meta charset="utf-8"><title>Step 8.6 · Transformed annotations</title>
<style>body{font:17px/1.5 system-ui;color:#123450;margin:2% auto;padding:0 3%;max-width:1250px}nav{position:sticky;top:0;background:white;padding:12px 0}section{display:flex;gap:1%}figure{margin:0;width:49%}svg{width:100%}rect{fill:none;stroke-width:3}.orig{stroke:#ffb240}.mapped{stroke:#31dcff;stroke-dasharray:9 5}.human{stroke:#ff78e9;stroke-dasharray:5 3}.offorig .orig,.offmapped .mapped,.offhuman .human{display:none}h2{margin-bottom:6px}</style>
<h1>Step 8.6 · Comparing the same scene across versions</h1>
<p>The left photo is the reviewed version. The right is the pilot version. Boxes on the right are checks on coordinate alignment. None are detector predictions.</p><nav>''']
for key,legend in [('orig','Orange · archive'),('mapped','Blue · projected archive'),('human','Pink · earlier human box and its projection')]:
    page.append(f"""<label><input type="checkbox" checked onchange="document.body.classList.toggle('off{key}',!this.checked)"> {legend}</label>  """)
page.append('</nav>')
evidence=json.loads((D.parent/'reconciliation/evidence.json').read_bytes())['review']
for k,item in data.items():
    page.append(f"<h2>R{k} · {choices['R'+k]['choice']}</h2><section>")
    for side in ['review','pilot']:
        raw=base64.b64encode((base/item[side]).read_bytes()).decode()
        page.append(f'<figure><figcaption>{side.title()}</figcaption><svg viewBox="0 0 640 640"><image width="640" height="640" href="data:image/jpeg;base64,{raw}"/>')
        if side=='review':
            layers={'orig':[b[1:] for b in evidence[k]['source_boxes']],'human':[b[1:] for b in evidence[k]['human']]}
        else:
            layers={'orig':item['original'],'mapped':item['source_boxes']['projected'],'human':item['human']['projected']}
        for key,boxes in layers.items():
            for x,y,X,Y in boxes:
                page.append(f'<rect class="{key}" x="{x}" y="{y}" width="{X-x}" height="{Y-y}"/>')
        page.append('</svg></figure>')
    page.append('</section>')
(D/'compare.html').write_text(''.join(page),encoding='utf-8')
