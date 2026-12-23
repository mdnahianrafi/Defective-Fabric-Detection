"""Step 8.6B. Draft only. Run with ordinary Python, without -O."""
import base64, csv, hashlib, json, random, runpy
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

D = Path(__file__).resolve().parent
R = D.parent/'reconciliation'
root = D.parents[1]
if not __debug__:
    raise RuntimeError("Enable checks")

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, data):
    with (D/name).open('w', newline='', encoding='utf8') as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

lock = root/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock) == read(root/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref = read(lock)
base = root.parent/ref['source_roots']['local_dataset']
e = ref['fit_and_tuning_exclusions']
blocked = set(e['groups']) | set(read(D.parent/'expanded/auxiliary_holds.json')) | set(read(D.parent/'initial_positive_only/similarity_holds.json'))
blocked.update(x['provisional_family'] for x in rows(root/'step7/islam_pair_feasibility/candidate_pairs.csv'))
inventory = rows(root/'step2/provisional_groups.csv')
scene = runpy.run_path(str(root/'step5/verify_sources.py'))['scene_groups'](inventory, rows(root/'step5/pair_screen.csv'))
pixels = {x['pixel_sha256'] for x in inventory if x['path'] in e['local_paths']}
draft = rows(D.parent/'reconstruction/development_draft.csv')
assert len(draft)==303
parent = {x['id']:x['id'] for x in rows(R/'representatives.csv')}
assert len(parent)==347

def find(k):
    while parent[k]!=k:
        k = parent[k]
    return k

def join(a,b):
    a,b = sorted((find(a),find(b)))
    parent[b] = a

clusters = {}
pending = set()
for x in rows(R/'scene_groups.csv'):
    join(x['case'], clusters.setdefault(x['cluster'],x['case']))
    if x['proposal']=='review':
        pending.add(x['case'])
for x in rows(R/'near_names.csv'):
    join(x['val'],x['train'])
for x in rows(R/'geometry.csv'):
    if int(x['points'])>=8:
        join(x['a'],x['b'])
units = defaultdict(list)
for k in sorted(parent):
    units[find(k)].append(k)
by_id = {x['case']:x for x in draft}
assert len(by_id)==303
audit = []
for unit, members in units.items():
    if not any(k in by_id for k in members):
        continue
    veto = 'held member' if unit.startswith('H') else 'scene review' if pending.intersection(members) else ''
    role = 'T' if any(k.startswith('T') for k in members) else 'V'
    eligible = []
    for k in members:
        if k not in by_id:
            assert k.startswith('H')
            continue
        x = by_id[k]
        reasons = [s for s in x['hold_reason'].split(' | ') if s and not s.startswith(('scene ', 'possible capture neighbor'))]
        if not reasons and k.startswith(role):
            eligible.append(k)
    # Preserve earlier candidates first. Never recycle a validation image into training.
    pick = min(eligible, key=lambda k:(by_id[k]['proposal']=='hold',k)) if eligible and not veto else ''
    audit.append(dict(unit=unit,members=' '.join(members),representative=pick,reason=veto or ('one per unit' if pick else 'no eligible original-role image')))
    for k in members:
        if k in by_id:
            x = by_id[k]
            x['component'] = unit
            x['candidate'] = ('train' if role=='T' else 'validation') if k==pick else 'hold'
save('units.csv',audit)
for x in draft:
    if x['source']=='Pathirana':
        x.update(component=x['unit'],candidate=x['proposal'])
    assert x['group'] not in blocked and x['path'] not in e['local_paths']
    assert x['pixel_hash'] not in pixels and x['sha256'] not in e['exact_image_sha256']
    assert sha(base/x['path'])==x['sha256'] and x['authorized_for_fit']=='no'
active = [x for x in draft if x['candidate']!='hold']
for field in ('group','component','sha256','pixel_hash','path'):
    assert len({x[field] for x in active})==len(active)
save('candidates.csv',draft)
print(Counter((x['proposal'],x['candidate']) for x in draft))
print(Counter((x['reference_label'],x['candidate']) for x in active))

prior = {x['group'] for x in draft}
features = {x['path']:int(x['phash'],16) for x in map(json.loads,(root/'step2/image_features.jsonl').read_text().splitlines()) if x.get('phash')}
pool = {}
watch = []
for x in inventory:
    if x['folder'] not in ('stain','defect_free'):
        continue
    g = scene[x['group_id']]
    if g in prior or g in blocked or x['path'] in e['local_paths'] or x['sha256'] in e['exact_image_sha256'] or x['pixel_sha256'] in pixels:
        watch.append(features[x['path']])
    else:
        pool.setdefault(g,x)
print(Counter(x['folder'] for x in pool.values()))

rng = random.Random(20261214)
items = []
for x in draft:
    if x['hold_reason'] in ('refine_stain','stain_recheck'):
        items.append((x['case'],x['group'],x['path'],x['sha256']))
assert len(items)==6
for folder,n in [('stain',8),('defect_free',2)]:
    candidates = sorted(g for g,x in pool.items() if x['folder']==folder)
    rng.shuffle(candidates)
    for g in candidates:
        x = pool[g]
        h = features[x['path']]
        if min((h^p).bit_count() for p in watch)<=12:
            continue
        watch.append(h)
        items.append(('new',g,x['path'],x['sha256']))
        n -= 1
        if not n:
            break
    assert not n
rng.shuffle(items)
key, photos = [], []
for i,(origin,g,path,digest) in enumerate(items,1):
    file = base/path
    assert sha(file)==digest
    with Image.open(file) as im:
        im.load()
        assert im.getexif().get(274,1)==1
        meta = dict(id=f'B{i:02}',width=im.width,height=im.height,sha256=digest)
        photos.append(dict(**meta,src='data:'+Image.MIME[im.format]+';base64,'+base64.b64encode(file.read_bytes()).decode()))
    key.append(dict(**meta,origin=origin,group=g,path=path,authorized_for_fit='no'))
assert len(set(x['group'] for x in key))==16
save('review_key.csv',key)
html = (D/'template.html').read_text(encoding='utf8')
(D/'REVIEW.html').write_text(html.replace('__PHOTOS__',json.dumps(photos)),encoding='utf8')
