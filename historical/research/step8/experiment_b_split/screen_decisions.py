import csv,html
from pathlib import Path
rows=list(csv.DictReader(open('candidates.csv')))
train_hold={'B001':'Very dark exposure','B003':'Very dark exposure','B007':'Isolated dark speck','B048':'Irregular pale threads blend with pattern','B052':'Muted pattern and dark patch hard to separate','B057':'Very dark exposure'}
test_hold={'B022':'Very dark exposure','B023':'Low contrast','B025':'Isolated dark speck','B033':'Very dark exposure','B070':'Very dark exposure','B072':'Dense texture makes isolated flecks ambiguous'}
stain={'B081':'Localized ring-like mark','B086':'Several dark blotches','B090':'Compact dark patch near left edge','B092':'Localized spot near right edge','B093':'Multiple distinct dark marks','B095':'Curved dark mark'}
scene={'B074':'Possible shared edge mark with B075','B075':'Possible shared edge mark with B074','B085':'Possible shared blotch with B098','B098':'Possible shared blotch with B085'}
for r in rows:
 i,p=r['id'],r['pool']
 if p.startswith('Liu'):
  hold=train_hold|test_hold
  r.update(decision='hold' if i in hold else 'clean visual screen passed',
           reason=hold.get(i,'No distinct abnormal mark seen in whole-photo screen.'), target='background' if i not in hold else '')
 elif i in stain:
  r.update(decision='positive review candidate',reason=stain[i]+'; confirm context and draw reference boxes.',target='visible_stain candidate')
 elif i in scene:
  r.update(decision='hold',reason=scene[i],target='')
 elif p=='Pathirana prior validation only':
  r.update(decision='development only',reason='Previously assigned to validation. Requires review if reused for development.',target='')
 else:
  r.update(decision='hold',reason='Fold and lighting ambiguity.',target='')
with open('screened_split.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def esc(s):return html.escape(s,quote=True)
body=[]
for r in rows:
 path='../../../Dataset Images/Dataset_for_Model/'+r['path']
 body.append(f'<article><a href="{esc(path)}"><img loading="lazy" src="{esc(path)}" alt="{r["id"]}"></a><strong>{r["id"]} · {esc(r["decision"])}</strong><p>{esc(r["pool"])}<br>{esc(r["reason"])}</p></article>')
Path('Review.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Experiment B split review</title><style>body{font:16px system-ui;background:#f5f5f1;color:#172d35;margin:20px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:16px}img{width:100%;height:190px;object-fit:contain;background:#24333b}article{min-width:0}p{margin:.4em 0}</style><h1>Experiment B split review</h1><p>Click a photo to open its original pixels. Decisions are from a visual screen.</p><main>'''+''.join(body)+'</main></html>',encoding='utf8')
from collections import Counter
print(Counter((r['pool'],r['decision']) for r in rows))
