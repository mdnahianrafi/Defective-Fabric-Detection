"""Step 8.13. Development-only feasibility and geometry. No training labels exported."""
import csv
import json
import sys
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from scipy.ndimage import label, find_objects

D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
sys.path.insert(0,str(S))
from prepare import annotations, CLASSES, digest, rows
from similarity import orientations

def load(p):
    return json.loads(p.read_bytes())

def save(file,data):
    with (D/file).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

if not __debug__:
    raise RuntimeError('Assertions required')
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert digest(lock)==load(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref=load(lock)
root=R.parent/ref['source_roots']['local_dataset']
e=ref['fit_and_tuning_exclusions']
inv={i['path']:i for i in rows(R/'step2/provisional_groups.csv')}
blocked=set(e['local_paths'])
pixels={inv[p]['pixel_sha256'] for p in blocked}
def safe(p):
    i=inv[p]
    return (p not in blocked and i['group_id'] not in e['groups'] and
            i['sha256'] not in e['exact_image_sha256'] and i['pixel_sha256'] not in pixels
            and e['islam_capture_series'].lower() not in p.lower())

options={o['case']:o for o in rows(S/'reconciliation_c/updated_options.csv')}
pil={r['case']:r for r in rows(S/'pilot_02/manifest.csv')}
g=load(S/'review_g/sensitivity.json')['after']
units={k:u[0] for u in g['units'] for k in u}
held=set(load(S/'expanded/auxiliary_holds.json'))|set(load(S/'initial_positive_only/similarity_holds.json'))
held.update(x['provisional_family'] for x in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv'))
members={r['path']:r for r in rows(R/'step5/islam_matches.csv')}
boxes=annotations()
pool={}
for k,o in options.items():
    if k not in pil and (k not in units or o['label']=='Foreign_yarn'):
        continue
    p=o['path']
    assert safe(p) and o['group'] not in held and digest(root/p)==inv[p]['sha256']
    if k in pil:
        r=pil[k]
        assert r['group']==o['group'] and r['sha256']==inv[p]['sha256']
        source,role,unit,count='Pathirana',r['split'],r['group'],int(r['boxes'])
    else:
        m=members[p]
        assert m['screened_group']==o['group'] and m['sha256']==inv[p]['sha256']
        labels=boxes[m['member']]
        assert {CLASSES[c] for c,b in labels}=={o['label']}
        source,role,unit,count='Islam',o['role'].replace('validation','val'),units[k],len(labels)
    pool[p]=(source,role,o['label'],unit,count)
assert len(pool)==76 and len({inv[p]['pixel_sha256'] for p in pool})==76
assert not ({v[3] for v in pool.values() if v[1]=='train'} & {v[3] for v in pool.values() if v[1]=='val'})
summary=[]
for src,role,target in sorted({v[:3] for v in pool.values()}):
    subset=[v for v in pool.values() if v[:3]==(src,role,target)]
    summary.append(dict(source=src,role=role,target=target,photos=len(subset),
                        units=len({v[3] for v in subset}),source_boxes=sum(v[4] for v in subset)))
save('support.csv',summary)

stage=Path('F:/fabricdetection/journal_source_repair_v2')
masks=defaultdict(list)
for r in rows(stage/'audit/mask_inventory.csv'):
    masks[r['defect_filename']].append(r)
native={r['path']:r for r in rows(R/'step5/aitex_native_codes.csv')}
strips=[p for p,i in inv.items() if i['folder']=='Defect_images' and safe(p)
        and Path(p).stem[-2:] not in e['aitex_all_roots_fabric_codes']]
assert len(strips)==54
strip_rows=[]
components=[]
pair_rows=rows(R/'step5/pair_screen.csv')
scene=runpy.run_path(str(R/'step5/verify_sources.py'))['scene_groups'](list(inv.values()),pair_rows)
prior={scene[r['group_id']] for r in rows(R/'step3/custody_only/sample_key.csv')}
prior.update(r['group_id'] for r in load(R/'step6/custody_only/sample_key.json')['records'])
uncertain={scene[r[k]] for r in pair_rows if r['review_decision']=='uncertain' for k in ('group_a','group_b')}
for p in sorted(strips):
    name=Path(p).name
    fabric=Path(p).stem[-2:]
    assert digest(root/p)==inv[p]['sha256']
    with Image.open(root/p) as im:
        width,height=im.size
        assert width>=640 and height==256
    binary=np.zeros((height,width),bool)
    for r in masks[name]:
        f=stage/'extracted_staging/masks'/r['mask_path']
        assert digest(f)==r['mask_byte_sha256']
        with Image.open(f) as im:
            assert im.size==(width,height)
            binary |= np.asarray(im.convert('L'))>127
    assert len(masks[name])==int(native[p]['masks']) and binary.sum()==int(native[p]['positive_pixels'])
    ids,n=label(binary,structure=np.ones((3,3),int))
    starts=sorted(set(range(0,width-640+1,480))|{width-640})
    coverage=np.zeros(width,bool)
    for x in starts:
        coverage[x:x+640]=True
    assert coverage.all() and len(starts)==len(set(starts))
    areas=np.bincount(ids.ravel())
    for j,(ys,xs) in enumerate(find_objects(ids),1):
        w,h=xs.stop-xs.start,ys.stop-ys.start
        full=sum(x<=xs.start and xs.stop<=x+640 for x in starts)
        components.append(dict(strip=name,fabric=fabric,component=j,width=w,height=h,
            pixels=areas[j],fill=round(areas[j]/(w*h),5),short_side_at_640=min(w,h)*640/width,
            containing_tiles=full))
    group=scene[inv[p]['group_id']]
    strip_rows.append(dict(strip=name,fabric=fabric,width=width,previous_batch=int(group in prior),
        uncertain=int(group in uncertain),masks=len(masks[name]),pixels=binary.sum(),
        components=n,tiles=len(starts),positive_tiles=sum(bool(binary[:,x:x+640].any()) for x in starts)))
save('components.csv',components)
print('strips',Counter((r['fabric'],r['masks'],r['pixels']>0) for r in strip_rows))
print('components',len(components),'singletons',sum(c['pixels']==1 for c in components),
      'under2',sum(c['short_side_at_640']<2 for c in components),'full',Counter(c['containing_tiles'] for c in components))
print('tiles',sum(r['tiles'] for r in strip_rows),sum(r['positive_tiles'] for r in strip_rows))

features={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
screen=[]
paths=sorted(pool)+sorted(strips)
for p in paths:
    ph=orientations(root/p)
    assert ph[0]==features[p]
    for q in paths:
        if p==q or (p in pool and q in pool and pool[p][0]==pool[q][0]):
            continue
        dist=min((h^features[q]).bit_count() for h in ph)
        if dist<=12 or inv[p]['pixel_sha256']==inv[q]['pixel_sha256']:
            screen.append([Path(p).name,Path(q).name,dist])
    for q in sorted(blocked):
        dist=min((h^features[q]).bit_count() for h in ph)
        if dist<=12:
            screen.append([Path(p).name,'protected',dist])
(D/'flags.json').write_text(json.dumps(sorted(screen),indent=2))
print('flags',len(screen),screen[:3])
flagged={name for a,b,_ in screen for name in (a,b)}
for r in strip_rows:
    r['flagged']=int(r['strip'] in flagged)
    r['strict_candidate']=int(r['pixels']>0 and not any(r[k] for k in ('flagged','previous_batch','uncertain')))
save('strips.csv',strip_rows)
print('pool flags',[(options[k]['case'],options[k]['label']) for k in options if options[k]['path'] in pool and Path(options[k]['path']).name in flagged])
strict={r['strip'] for r in strip_rows if r['strict_candidate']}
print('strict',len(strict),Counter(r['fabric'] for r in strip_rows if r['strict_candidate']))
print('strict tiles',sum(r['tiles'] for r in strip_rows if r['strict_candidate']),
      sum(r['positive_tiles'] for r in strip_rows if r['strict_candidate']))
print('strict geometry',Counter(c['containing_tiles'] for c in components if c['strip'] in strict))
with ZipFile(S/'extended_30/Step_8_8_20261214_112629.zip') as z:
    meta=json.loads(z.read('environment.json'))
    print(meta['gpu'],meta['seconds_training'],meta['peak_allocated_bytes']/2**30)

# No allocation. Count roles twice to show the effect of holding a full scene unit.
flag_units={v[3] for p,v in pool.items() if Path(p).name in flagged}
assert not {v[3] for v in pool.values() if v[1]=='val'} & flag_units
held_cases=sorted(k for k in units if units[k] in flag_units)
conservative=[v for v in pool.values() if v[3] not in flag_units and v[1]=='train']
print('scenario hold',held_cases,'remaining',Counter(v[2] for v in conservative))
assert len(conservative)==64 and sum(v[4] for v in conservative)==59
wide={c['strip'] for c in components if c['containing_tiles']==0}
print('strict without full containment',len(strict & wide))
budgets=[]
def budget(name,images):
    batches=(images+3)//4
    budgets.append(dict(scenario=name,inputs_per_epoch=images,batches_per_epoch=batches,
        batches_30_epochs=batches*30,linear_seconds=round(meta['seconds_training']*batches/7,1)))
budget('Observed stain pilot',len(pil)-sum(r['split']=='val' for r in pil.values()))
budget('Islam draft after precaution',sum(v[0]=='Islam' for v in conservative))
budget('Photo pool if relabeled',len(conservative))
for code in sorted({r['fabric'] for r in strip_rows if r['strict_candidate']}):
    fit=[r for r in strip_rows if r['strict_candidate'] and r['fabric']!=code]
    budget('Photo pool plus tiles with fabric '+code+' omitted',len(conservative)+sum(r['tiles'] for r in fit))
save('runtime.csv',budgets)
