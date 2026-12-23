from inputs import *
import io,re,math
from PIL import Image
import numpy as np
assert len(by)==5928 and len(liu)==2896 and len(clean)==140
assert set(ex['liu_folders_held_for_source_check'])=={'lattice','printed'}
prior=R/'step3/submissions/4c8b3a4a09fc'
file=prior/'reviewer_A_labels_original.json'
assert sha(file)==load(prior/'validation.json')['submission_sha256']
labels=load(file)['records']
reviews={t['path']:t for t in step3 if t['folder'] in ('printed','lattice')}
assert len(reviews)==200
used={by[k]['group'] for k in reviews}
blocked={r['group'] for r in inv if r['status'] in ('protected','paired reserve')}
other={r['group'] for r in train+held}
seen=set()
feat=[json.loads(l) for l in (R/'step2/image_features.jsonl').read_text(encoding='utf8').splitlines()]
assert all(by[t['path']]['sha256']==t['sha256'] for t in feat)
hashes={t['path']:int(t['phash'],16) for t in feat}
values=np.array(list(hashes.values()),dtype=np.uint64)
groups=[by[p]['group'] for p in hashes]
out=[]
for t in liu:
 p=t['path'];k=t['group'];f=group[p]['folder']
 assert group[p]['sha256']==t['sha256']
 if p in reviews:
    a=labels[reviews[p]['image_id']]
    assert a['reviewed']=='yes' and a['verdict']=='no_visible_defect' and a['ambiguous']=='no' and not a['objects']
    assert t['sha256']==reviews[p]['source_sha256']
 role='protected' if k in blocked else 'reviewed' if p in reviews else 'related' if k in used or k in seen else 'fresh unknown'
 seen.add(k)
 near={groups[i] for i in np.flatnonzero(np.bitwise_count(values^np.uint64(hashes[p]))<=12)}-{k}
 out.append(dict(path=p,texture=f,group=k,sha256=t['sha256'],first_pass=int(p in reviews),status=role,near_reviewed=len(near&used),near_excluded=len(near&blocked),near_photo_plan=len(near&other),train_allowed=0))
save('liu.csv',out)
print('Liu',Counter((r['texture'],r['status']) for r in out))
print('Liu no stored hash flags',Counter(r['texture'] for r in out if r['status']=='fresh unknown' and not any(r[k] for k in ['near_reviewed','near_excluded','near_photo_plan'])))
print('same hash support',sum(t['near_photo_plan']>0 for t in out if t['status']=='reviewed'))
assert len(seen)==2889 and sum(r['status']=='fresh unknown' for r in out)==2684
held_codes=set(ex['aitex_all_roots_fabric_codes'])
locked={t['sha256'] for t in ref['items']}
dev={t['sha256'] for t in step6 if t['reference']=='AITEX source-clean'}
assert len(dev)==12
masks=defaultdict(list)
for t in read(stage/'audit/mask_inventory.csv'):masks[t['defect_filename']].append(t)
native={Path(t['path']).name:t for t in read(R/'step5/aitex_native_codes.csv')}
details={t['strip']:t for t in strip}
def starts(w):return sorted(set(range(0,w-639,480))|{w-640})
rows=[]
def record(name,fabric,kind,status,tiles=0,foreground=0):
 rows.append(dict(strip=name,fabric=fabric,kind=kind,status=status,tiles=tiles,foreground_tiles=foreground))
for t in inv:
 if t['source']!='AITEX':continue
 p=t['path'];name=Path(p).name;code=name[-6:-4]
 if t['status']=='protected':
    record(name,code,'local','reserved' if t['sha256'] in locked else 'exclusion')
    continue
 r=details[name]
 assert code==r['fabric'] and code not in held_codes
 if not int(r['strict_candidate']):
    record(name,code,'local','prior or flagged' if int(r['pixels']) else 'missing or empty mask')
    continue
 path=R.parent/ref['source_roots']['local_dataset']/p
 assert sha(path)==t['sha256']
 with Image.open(path) as img:w,h=img.size
 a=np.zeros((h,w),bool)
 for m in masks[name]:
    mp=stage/'extracted_staging/masks'/m['mask_path']
    assert sha(mp)==m['mask_byte_sha256']
    with Image.open(mp) as im:a|=np.asarray(im.convert('L'))>127
 assert int(a.sum())==int(r['pixels'])>0
 xx=starts(w)
 positives=sum(bool(a[:,i:i+640].any()) for i in xx)
 assert positives==int(r['positive_tiles'])
 record(name,code,'local','positive candidate',len(xx),positives)
positive=Counter(t['fabric'] for t in rows if t['status']=='positive candidate')
assert sum(positive.values())==38
for t in clean:
 h=t['byte_sha256'];code=t['fabric_code'];name=t['filename']
 if h in locked:status='reserved'
 elif code in held_codes:status='held fabric'
 elif h in dev:status='prior review'
 elif code not in positive:status='no matched positives'
 else:status='matched source-clean'
 n=0
 if status in ['prior review','matched source-clean','no matched positives']:
    p=stage/'extracted_staging/clean'/t['relative_path']
    assert sha(p)==h
    with Image.open(p) as im:
        assert im.size==(int(t['width']),256)
        n=len(starts(im.width))
 record(name,code,'staged clean',status,n)
save('aitex.csv',rows)
assert len(rows)==246 and len({t['byte_sha256'] for t in clean})==140
print('AITEX',Counter(t['status'] for t in rows))
print('matched',Counter(t['fabric'] for t in rows if t['status']=='matched source-clean'))
print('tiles',sum(t['tiles'] for t in rows if t['status']=='matched source-clean'))
print('codes',Counter(t['fabric'] for t in rows))
print('mask inconsistencies',[(k,t['positive_pixels']) for k,t in native.items() if not int(t['positive_pixels'])])
print('without positive',Counter(t['fabric'] for t in rows if t['status']=='no matched positives'))
