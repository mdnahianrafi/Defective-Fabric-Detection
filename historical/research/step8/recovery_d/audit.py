"""Step 8.6D. Audit only, no role changes. Run from the project root."""
import sys, json, csv
from collections import defaultdict, Counter
from pathlib import Path


D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(D.parent))
from prepare import rows, annotations, CLASSES, orientations, digest

def read(p):
    return json.loads(p.read_bytes())

def write(name, data):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

if not __debug__:
    raise RuntimeError('Enable checks')
M=R/'methodology/multiclass_v1'
L=R/'step7/evaluation_lock/manifest_v2.json'
assert digest(L)==read(M/'protocol.json')['reference_sha256']
lock=read(L)
base=R.parent/lock['source_roots']['local_dataset']
e=lock['fit_and_tuning_exclusions']
excluded=set(e['groups'])
items=rows(R/'step5/islam_matches.csv')
groups=defaultdict(list)
for x in items:
    groups[x['screened_group']].append(x)
    if x['path'] in e['local_paths'] or x['sha256'] in e['exact_image_sha256'] or e['islam_capture_series'].lower() in x['path'].lower():
        excluded.add(x['screened_group'])
screened={x['provisional_family'] for x in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv')}
held={x['group']:x for x in rows(M/'holds_index.csv')}
pilot={x['group']:x for x in rows(D.parent/'recovery/candidates.csv') if x['source']=='Islam'}
roles={g:'held' for g in held}
roles.update({g:'pilot_train' if x['case'].startswith('T') else 'pilot_val' for g,x in pilot.items()})
roles.update({g:'held' for g in read(D.parent/'initial_positive_only/similarity_holds.json')})
roles.update({g:'screened' for g in screened})
roles.update({g:'excluded' for g in excluded})
assert set(groups)<=roles.keys()
labels=annotations()
target={'Hole','Sewing_error'}
inventory=[]
for g,variants in sorted(groups.items()):
    source={CLASSES[i] for x in variants for i,_ in labels[x['member']]}
    if source & target:
        inventory.append(dict(group=g,labels='|'.join(sorted(source)),role=roles[g],variants=len(variants)))
write('inventory.csv',inventory)
print(Counter((x['role'],x['labels']) for x in inventory))
watch={x['group']:x for x in rows(D.parent/'reconciliation/hole_screen.csv')}
hashes={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
refs=[(x['screened_group'],hashes[x['path']]) for x in items]
links=[]
summary=[]
for row in inventory:
    if row['role']!='held':
        continue
    g=row['group']
    assert row['labels']==held[g]['source_labels']
    best={}
    for x in groups[g]:
        p=base/x['path']
        assert digest(p)==x['sha256']
        views=orientations(p)
        assert views[0]==hashes[x['path']]
        for other,h in refs:
            if other==g:
                continue
            distance=min((v^h).bit_count() for v in views)
            if distance<=12 and distance<best.get(other,13):
                best[other]=distance
    assert best or held[g]['reason']!='perceptual_match'
    for other,d in sorted(best.items()):
        links.append(dict(group=g,other=other,role=roles[other],distance=d))
    counts=Counter(roles[o] for o in best)
    summary.append(dict(**row,case=watch.get(g,{}).get('id',''),visual=watch.get(g,{}).get('visual_screen',''),
                        **{k:counts[k] for k in ['excluded','screened','pilot_train','pilot_val','held']},
                        reason=held[g]['reason'],closest=min(best.values(),default=''),authorized_for_fit='no'))
write('links.csv',links)
write('holds.csv',summary)
old={(x['group'],x['other_group'],int(x['distance'])) for x in rows(D.parent/'reconciliation/similarity_links.csv')}
assert old=={(x['group'],x['other'],x['distance']) for x in links if x['group'] in watch}
print(len(links),len(old))
for x in summary:
    if not x['excluded']+x['screened']:
        print(x['case'] or held[x['group']]['candidate_path'].split('/')[-1][:20],x['visual'],x['pilot_train'],x['pilot_val'],x['held'])


