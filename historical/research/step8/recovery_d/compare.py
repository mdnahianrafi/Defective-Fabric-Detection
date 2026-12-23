"""Check the Sew3/T063 link and embed original development photos for adjudication."""
import sys,base64,json
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from prepare import rows,digest,orientations,annotations,CLASSES
R=D.parents[1]
base=R.parent/'Dataset Images/Dataset_for_Model'
if not __debug__:
    raise RuntimeError('Enable checks')
a=next(x for x in rows(D/'triage.csv') if x['case']=='Sew3')
b=next(x for x in rows(D.parent/'recovery/candidates.csv') if x['case']=='T063')
assert a['pilot_links']==b['case'] and not a['near'] and not a['geometry']
items=rows(R/'step5/islam_matches.csv')
labels=annotations()
ph={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
html="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Step 8.6D · Sewing review</title>
<style>body{font:17px/1.5 system-ui;color:#143449;margin:2% auto;padding:0 3%;max-width:1400px}main{display:grid;grid-template-columns:1fr 1fr;gap:12px}img{width:100%;display:block}a{color:#006b64}summary{cursor:pointer;padding:12px 0}section{min-width:0}@media(max-width:720px){main{grid-template-columns:1fr}}</style>
<h1>Step 8.6D · One scene comparison</h1>
<p>Do A and B show the same physical garment or scene? Compare the seam, stripes, construction and surrounding details. Check the other versions below. If the evidence is insufficient, choose unsure.</p>
<p>Does A show a visible sewing error? Reply in chat with both judgments. No file export is needed.</p><main>"""
for side,x in zip('AB',[a,b]):
    group=x['group']
    variants=sorted([v for v in items if v['screened_group']==group],key=lambda v:v['path']!=x['path'])
    assert variants[0]['path']==x['path']
    html+=f'<section><h2>Photo {side}</h2>'
    best={}
    for i,v in enumerate(variants):
        p=base/v['path']
        assert digest(p)==v['sha256']
        views=orientations(p)
        assert views[0]==ph[v['path']]
        for t in items:
            other=t['screened_group']
            if other!=group:
                d=min((h^ph[t['path']]).bit_count() for h in views)
                if d<=12:
                    best[other]=min(d,best.get(other,13))
        if i==1:
            html+='<details><summary>Other versions</summary>'
        html+=f'<img alt="Photo {side}, version {i+1}" src="data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
    if len(variants)>1:
        html+='</details>'
    html+='</section>'
    print(side,len(variants),len(best),sorted(best.values())[:8],[(CLASSES[j],box) for j,box in labels[variants[0]['member']]])
(D/'COMPARE.html').write_text(html+'</main>',encoding='utf8')
