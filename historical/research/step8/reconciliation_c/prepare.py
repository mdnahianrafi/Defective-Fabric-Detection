"""Prepare the Step 8.6C development review without changing membership."""
import base64, csv, hashlib, json, random, runpy
from pathlib import Path
from PIL import Image
D=Path(__file__).resolve().parent
B=D.parent/'recovery'
R=D.parents[1]
if not __debug__:
    raise RuntimeError('Enable assertions')
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(name,data):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

lock=R/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock)==read(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
assert sha(B/'step_8_6b_review.json')=='b20d027cf7652f414dca50cc52fd6f2d71761d7e29b434e36390eded3ed5ffc4'
ref=read(lock)
base=R.parent/ref['source_roots']['local_dataset']
e=ref['fit_and_tuning_exclusions']
inv=rows(R/'step2/provisional_groups.csv')
groups=runpy.run_path(str(R/'step5/verify_sources.py'))['scene_groups'](inv,rows(R/'step5/pair_screen.csv'))
paths={x['path']:x for x in inv}
blocked=set(e['groups'])|set(read(D.parent/'expanded/auxiliary_holds.json'))|set(read(D.parent/'initial_positive_only/similarity_holds.json'))
blocked.update(x['provisional_family'] for x in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv'))
pixels={x['pixel_sha256'] for x in inv if x['path'] in e['local_paths']}
prior={x['group']:x for x in rows(B/'candidates.csv')}
batch=rows(B/'batch_review.csv')
answers={a['id']:a for a in read(B/'step_8_6b_review.json')['answers']}
old=read(D.parent/'reconciliation/evidence.json')['review']
items=[]
proposal=[]
for x in batch:
    a=answers[x['case']]
    assert a['sha256']==paths[x['path']]['sha256']
    if x['hold']:
        before=[] if x['origin']=='new' else [b[1:] for b in old[x['origin'][1:]]['human']]
        items.append((x['case'],x['path'],before,[b['xyxy'] for b in a['boxes']]))
    else:
        if x['group'] in prior:
            assert prior[x['group']]['candidate']=='hold'
        proposal.append(dict(case=x['case'],group=x['group'],path=x['path'],label='stain_candidate' if a['boxes'] else 'reviewed_negative',role='unassigned',authorized_for_fit='no'))
for x in prior.values():
    if x['candidate']!='hold':
        proposal.append(dict(case=x['case'],group=x['group'],path=x['path'],label=x['reference_label'],role=x['candidate'],authorized_for_fit='no'))
assert len(proposal)==len({x['group'] for x in proposal})==97
save('development_options.csv',proposal)
holes=[x for x in prior.values() if x['case'].startswith('V') and x['reference_label']=='Hole']
assert len(holes)==10 and all(x['candidate']=='hold' for x in holes)
save('hole_validation_audit.csv',holes)
v=next(x for x in holes if x['case']=='V039')
items.append(('V039',v['path'],[],[]))
seen=set(prior)|{x['group'] for x in batch}
features={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines()) if x.get('phash')}
watch=[]
pool={}
for x in inv:
    if x['folder'] not in ('stain','defect_free'):
        continue
    p=x['path']
    g=groups[x['group_id']]
    if g in blocked|seen or p in e['local_paths'] or x['pixel_sha256'] in pixels or x['sha256'] in e['exact_image_sha256']:
        watch.append(features[p])
    else:
        pool.setdefault(g,x)
rng=random.Random(861214)
for folder,n in [('stain',6),('defect_free',2)]:
    ids=sorted(g for g,x in pool.items() if x['folder']==folder)
    rng.shuffle(ids)
    for g in ids:
        p=pool[g]['path']
        h=features[p]
        if min((h^f).bit_count() for f in watch)<=12:
            continue
        watch.append(h)
        items.append(('new',p,[],[]))
        n-=1
        if not n:
            break
    assert n==0
rng.shuffle(items)
photos=[]
key=[]
for i,(origin,p,early,last) in enumerate(items,1):
    x=paths[p]
    g=groups[x['group_id']]
    assert g not in blocked and p not in e['local_paths'] and x['pixel_sha256'] not in pixels
    assert sha(base/p)==x['sha256'] and x['sha256'] not in e['exact_image_sha256']
    with Image.open(base/p) as im:
        im.load()
        assert im.getexif().get(274,1)==1
        info=dict(id=f'C{i:02}',width=im.width,height=im.height,sha256=x['sha256'])
        photos.append(dict(**info,early=early,last=last,src='data:'+Image.MIME[im.format]+';base64,'+base64.b64encode((base/p).read_bytes()).decode()))
    key.append(dict(**info,origin=origin,path=p,group=g,authorized_for_fit='no'))
assert len({x['group'] for x in key})==len({paths[x['path']]['pixel_sha256'] for x in key})==12
save('review_key.csv',key)
html=(B/'template.html').read_text(encoding='utf8').replace('8.6B','8.6C').replace('8_6b','8_6c')
html=html.replace('<output id="progress">','<label id="compare" hidden><input type="checkbox" id="prior"> Compare earlier boxes (blue) and last review (pink)</label><output id="progress">')
html=html.replace(' i=n;start=null;',""" i=n;start=null;el('prior').checked=false;el('compare').hidden=!photos[i].early.length;""")
html=html.replace('photos.forEach(p=>',"""el('prior').onchange=()=>paint()
photos.forEach(p=>""")
html=html.replace(' ctx.drawImage(img,0,0)',""" ctx.drawImage(img,0,0)
 if(el('prior').checked){
  ctx.lineWidth=4
  ctx.setLineDash([10,5])
  for(const [boxes,color] of [[photos[i].early,'#009aff'],[photos[i].last,'#ff409b']]){
   ctx.strokeStyle=color
   for(const [x,y,r,b] of boxes)ctx.strokeRect(x,y,r-x,b-y)
  }
  ctx.setLineDash([])
 }""")
html=html.replace('Inspect the entire image.', 'Inspect the entire image first. Compare earlier boxes where available, then draw your own in orange. Use Uncertain for unclear openings, shading or ambiguous marks.')
(D/'REVIEW.html').write_text(html.replace('__PHOTOS__',json.dumps(photos)),encoding='utf8')
print([(x['id'],x['origin']) for x in key if x['origin']!='new'])

# Illustrative grouped allocation, separate from the unchanged candidate roles.
trial=[dict(x) for x in proposal]
links=rows(B/'batch_links.csv')
assert len(links)==568 and all(int(x['inliers'])<8 for x in links)
assert len({paths[x['path']]['pixel_sha256'] for x in trial})==len(trial)
for label,count in [('stain_candidate',3),('reviewed_negative',1)]:
    additions=[x for x in trial if x['role']=='unassigned' and x['label']==label]
    additions.sort(key=lambda x:hashlib.sha256(('861214/'+x['group']).encode()).hexdigest())
    for j,x in enumerate(additions):
        x['role']='validation' if j<count else 'train'
assert all(x['role'] in ('train','validation') and x['authorized_for_fit']=='no' for x in trial)
save('split_scenario.csv',trial)
