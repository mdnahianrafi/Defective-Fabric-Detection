"""Step 8.12. Reconcile metadata and screen residual Pathirana files only."""
import csv
import hashlib
import json
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
S = D.parent
R = S.parent
sys.path.insert(0,str(S))
from similarity import orientations

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def load(path):
    return json.loads(path.read_bytes())

def save(name, records):
    if __name__ != '__main__':
        return
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

if not __debug__:
    raise RuntimeError('Run with assertions enabled')
lock = R/'step7/evaluation_lock/manifest_v2.json'
assert hashlib.sha256(lock.read_bytes()).hexdigest()==load(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref = load(lock)
excluded = ref['fit_and_tuning_exclusions']
local = {i['path'] for i in ref['items'] if i['root']=='local_dataset'}
assert len(ref['items'])==128 and len(local)==92
files = rows(R/'step1/image_inventory.csv')
groups = rows(R/'step2/provisional_groups.csv')
inv = {i['path']:i for i in groups}
assert len(files)==len(groups)==len(inv)==len({x['path'] for x in files})==5928
assert all(inv[i['path']]['sha256']==i['sha256'] for i in files)
scene=runpy.run_path(str(R/'step5/verify_sources.py'))['scene_groups'](groups,rows(R/'step5/pair_screen.csv'))
for i in groups:
    i['group_id']=scene[i['group_id']]
blocked = set(excluded['local_paths'])
assert local<=blocked<=inv.keys()
blocked_pixels = {inv[p]['pixel_sha256'] for p in blocked}
pairs = {i['provisional_family'] for i in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv')}
holds = set(load(S/'expanded/auxiliary_holds.json')) | set(load(S/'initial_positive_only/similarity_holds.json'))
source = dict(fabric_defect='Islam',stain='Pathirana',defect_free='Pathirana',
              Defect_images='AITEX',printed='Liu/FID',lattice='Liu/FID')
def protected(i):
    return (i['path'] in blocked or i['group_id'] in excluded['groups'] or
            i['pixel_sha256'] in blocked_pixels or i['sha256'] in excluded['exact_image_sha256'] or
            excluded['islam_capture_series'] in i['path'] or
            (i['folder']=='Defect_images' and Path(i['path']).stem[-2:] in excluded['aitex_all_roots_fabric_codes']))

options = rows(S/'reconciliation_c/updated_options.csv')
by_group = {o['group']:o for o in options}
assert len(by_group)==len(options)==107
screen = load(S/'review_g/sensitivity.json')['after']
units = {case:unit[0] for unit in screen['units'] for case in unit}
pilot = {i['case']:i for i in rows(S/'pilot_02/manifest.csv')}
scenario = {i['case'] for i in rows(S/'consolidation_h/stain_scenario.csv')}
assert len(pilot)==35 and len(scenario)==40 and pilot.keys()<=scenario
status = {}
support = defaultdict(lambda:defaultdict(list))
roles = {}
for o in options:
    case,group,label = o['case'],o['group'],o['label']
    i=inv[o['path']]
    assert not protected(i) and group==i['group_id'] and group not in pairs|holds
    if source[i['folder']]=='Pathirana':
        if case not in pilot:
            status[group]='pilot omissions' if case in scenario else 'prior similarity flags'
            continue
        item=pilot[case]
        assert item['sha256']==i['sha256'] and item['group']==group
        assert (int(item['boxes'])>0)==(label=='stain_candidate')
        unit=group
        role=item['split']
        status[group]='pilot '+role
    else:
        assert source[i['folder']]=='Islam'
        if case in screen['flagged']:
            status[group]='scene flags'
            continue
        if label=='Foreign_yarn':
            status[group]='inactive yarn'
            continue
        unit=units[case]
        role={'train':'train','validation':'val'}[o['role']]
        status[group]='screened draft '+role
    assert roles.setdefault(unit,role)==role
    support[label][role].append(unit)
assert len(status)==107 and sum(len(v) for a in support.values() for v in a.values())==76
coverage=[]
for label,a in sorted(support.items()):
    train,val = set(a['train']),set(a['val'])
    assert not train & val
    coverage.append(dict(label=label,train_photos=len(a['train']),train_units=len(train),
                         val_photos=len(a['val']),val_units=len(val),
                         balanced_two_fold_smaller_half=len(train|val)//2))
save('coverage.csv',coverage)
counts=defaultdict(list)
past={x['group'] for f in ('recovery/candidates.csv','recovery/review_key.csv','reconciliation_c/review_key.csv') for x in rows(S/f)}
remaining=[]
for i in groups:
    src=source[i['folder']]
    group=i['group_id']
    if i['path'] in local:
        reason='local reference'
    elif protected(i):
        reason='additional exclusion'
    elif src=='Liu/FID':
        reason='texture only'
    elif src=='AITEX':
        reason='strip only'
    elif group in pairs:
        reason='paired study pool'
    elif group in holds:
        reason='similarity hold'
    elif group in status:
        reason=status[group] if by_group[group]['path']==i['path'] else 'option group variant'
    elif group in past:
        reason='earlier review outside options'
    else:
        reason='outside current options'
        remaining.append(i)
    counts[src,reason].append(group)
ledger=[dict(source=s,category=c,files=len(v),groups_touched=len(set(v))) for (s,c),v in sorted(counts.items())]
assert sum(r['files'] for r in ledger)==5928
save('inventory.csv',ledger)
for s in sorted(set(source.values())):
    print(s,len({i['group_id'] for i in groups if source[i['folder']]==s}),
          {c:len(v) for (key,c),v in counts.items() if key==s})
features={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
pool={i['path'] for i in remaining if source[i['folder']]=='Pathirana'}
assert set(features)==inv.keys() and not pool & blocked
base=R.parent/ref['source_roots']['local_dataset']
flags=defaultdict(set)
for p in sorted(pool):
    assert hashlib.sha256((base/p).read_bytes()).hexdigest()==inv[p]['sha256']
    views=orientations(base/p)
    assert views[0]==features[p]
    for q,h in features.items():
        if p==q or all((v^h).bit_count()>12 for v in views):
            continue
        if q in pool:
            flags[p].add('within')
            flags[q].add('within')
        elif source[inv[q]['folder']]=='Pathirana':
            flags[p].add('prior')
        else:
            flags[p].add('other')
        if q in blocked:
            flags[p].add('protected')
assert len({inv[p]['group_id'] for p in pool})==len(pool)
screening=[]
for folder in ('stain','defect_free'):
    paths=[p for p in pool if inv[p]['folder']==folder]
    screening.append(dict(folder=folder,residual=len(paths),
        **{key:sum(key in flags[p] for p in paths) for key in ('within','prior','other','protected')},
        any_flag=sum(bool(flags[p]) for p in paths),unflagged=sum(not flags[p] for p in paths)))
save('folder_screen.csv',screening)
print(screening)
