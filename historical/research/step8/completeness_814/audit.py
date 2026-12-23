"""Evidence-only check. No images, split lists or model-ready labels are exported."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

D = Path(__file__).resolve().parent
S = D.parent
R = S.parent
sys.path.insert(0, str(S))
from prepare import rows, digest, annotations, CLASSES
from extended_30.metrics import overlap

def read(p):
    return json.loads(p.read_bytes())

def write(name, data):
    with (D/name).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

if not __debug__:
    raise RuntimeError('Use assertions')
lock = R/'step7/evaluation_lock/manifest_v2.json'
assert digest(lock)==read(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref = read(lock)
base = R.parent/ref['source_roots']['local_dataset']
ex = ref['fit_and_tuning_exclusions']
inventory = {r['path']:r for r in rows(R/'step2/provisional_groups.csv')}
pixels = {inventory[p]['pixel_sha256'] for p in ex['local_paths']}
options = {r['case']:r for r in rows(S/'reconciliation_c/updated_options.csv')}
pilot = {r['case']:r for r in rows(S/'pilot_02/manifest.csv')}
units = {k:u[0] for u in read(S/'review_g/sensitivity.json')['after']['units'] for k in u}
flagged = {a for a,b,d in read(S/'integration_813/flags.json') if b=='protected'}
hold = {units[k] for k in units if Path(options[k]['path']).name in flagged}
assert hold=={'T002'}
excluded = set(read(S/'expanded/auxiliary_holds.json')) | set(read(S/'initial_positive_only/similarity_holds.json'))
excluded.update(r['provisional_family'] for r in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv'))
excluded.update(r['group'] for r in rows(S/'reconciliation/priority_decisions.csv'))
decision = rows(S/'recovery_d/reviewer_decision.csv')[0]
excluded.update([decision['group_a'],decision['group_b']])
members = {r['path']:r for r in rows(R/'step5/islam_matches.csv')}
archive = annotations()
targets = ['broken_button','hole','sewing_error','visible_stain']
selected = [k for k in options if k in pilot or (k in units and units[k] not in hold and options[k]['label']!='Foreign_yarn')]
assert len(selected)==72
paths = {options[k]['path'] for k in selected}
reviews = defaultdict(list)
for keys, submission in [
    (rows(R/'step3/custody_only/sample_key.csv'),R/'step3/submissions/4c8b3a4a09fc/reviewer_A_labels_original.json'),
    (read(R/'step6/custody_only/sample_key.json')['records'],R/'step6/submissions/718cd5ae5f2b/step6_reviewer_A_labels (3).json')]:
    records=read(submission)['records']
    for key in keys:
        p=key.get('path')
        if p not in paths:
            continue
        assert key.get('source_sha256',key.get('sha256'))==inventory[p]['sha256']
        ident=key['image_id']
        a=records[ident]
        assert a['reviewed']=='yes' and a['ambiguous']=='no'
        assert all(o['label']=='stain_candidate' and o['uncertain']=='no' for o in a['objects'])
        coords=[[o[t] for t in ('x_min','y_min','x_max','y_max')] for o in a['objects']]
        assert a['verdict']==('target_defect_visible' if coords else 'no_visible_defect')
        reviews[p].append(('R'+ident[6:],coords,a))
for folder,file in [('recovery','step_8_6b_review.json'),('reconciliation_c','step_8_6c_review.json')]:
    keys={r['id']:r for r in rows(S/folder/'review_key.csv')}
    for a in read(S/folder/file)['answers']:
        p=keys[a['id']]['path']
        if p not in paths:
            continue
        assert a['sha256']==inventory[p]['sha256']
        assert all(b['type']=='Stain' for b in a['boxes'])
        coords=[b['xyxy'] for b in a['boxes']]
        assert a['decision']==('Visible defects' if coords else 'No visible defect')
        reviews[p].append((a['id'],coords,a))

matrix=[]
history=[]
seen={}
for k in selected:
    o=options[k]
    p=o['path']
    inv=inventory[p]
    assert o['group'] not in excluded and o['group'] not in ex['groups']
    assert p not in ex['local_paths'] and inv['sha256'] not in ex['exact_image_sha256']
    assert inv['pixel_sha256'] not in pixels and digest(base/p)==inv['sha256']
    assert o['authorized_for_fit']=='no'
    with Image.open(base/p) as im:
        w,h=im.size
    evidence=reviews[p]
    if k in pilot:
        r=pilot[k]
        assert r['sha256']==inv['sha256'] and o['group']==r['group']
        source,role,unit='Pathirana',r['split'],r['group']
        assert (w,h)==(int(r['width']),int(r['height']))
        assert evidence and evidence[-1][0]==k
        coords=json.loads(r['xyxy'])
        assert evidence[-1][1]==coords and len(coords)==int(r['boxes'])
        states=dict.fromkeys(targets,'verified absent')
        if coords:
            states['visible_stain']='present and complete'
        for ident,prior,a in evidence:
            assert (a['width'],a['height'])==(w,h)
            assert all(0<=x<u<=w and 0<=y<v<=h for x,y,u,v in prior)
            history.append(dict(case=k,review=ident,boxes=len(prior),note=a.get('notes',''),
                best_iou_to_latest=[round(max((overlap(b,c) for c in coords),default=0),4) for b in prior]))
        conflict=any(len(prior)!=len(coords) for _,prior,_ in evidence)
        if conflict:
            states['visible_stain']='partial'
        action='resolve count' if conflict else ('positive candidate' if coords else 'negative candidate')
        basis='whole-image review'
        absence_basis='inferred from exhaustive box instructions' if coords else 'explicit no visible defect'
    else:
        assert not evidence
        member=members[p]
        assert member['screened_group']==o['group'] and member['sha256']==inv['sha256']
        source,role,unit='Islam',o['role'].replace('validation','val'),units[k]
        labels=archive[member['member']]
        assert {CLASSES[i] for i,b in labels}=={o['label']}
        coords=[b for i,b in labels]
        states=dict.fromkeys(targets,'unknown')
        states[o['label'].lower()]='partial'
        basis='archive box only'
        absence_basis='no absence evidence'
        action='verify whole image'
    assert seen.setdefault(unit,role)==role
    assert all(0<=x<u<=w and 0<=y<v<=h for x,y,u,v in coords)
    matrix.append(dict(case=k,source=source,role=role,unit=unit,sha256=inv['sha256'],
        evidence=basis,absence_basis=absence_basis,review_ids=' '.join(x[0] for x in evidence),boxes=len(coords),
        edge_boxes=sum(x==0 or y==0 or u==w or v==h for x,y,u,v in coords),
        **states,disposition=action,authorized_for_fit='no'))
assert len({r['sha256'] for r in matrix})==len({inventory[p]['pixel_sha256'] for p in paths})==72
assert Counter(r['role'] for r in matrix)=={'train':64,'val':8}
assert {r['case'] for r in matrix if r['disposition']=='resolve count'}=={'C01'}
assert all(r['candidate']!='hold' for r in rows(S/'recovery/candidates.csv') if r['case'] in selected)
assert all((r['disposition'].endswith('candidate'))==all(r[t] in ('present and complete','verified absent') for t in targets) for r in matrix)
print(Counter((r['role'],r['disposition']) for r in matrix))
print('Reviews',len(history),'flags',[r['case'] for r in matrix if r['disposition']=='resolve count'])
print('Review repeats',[r for r in history if r['case']!=r['review']])
for role in ('train','val'):
    print(role,Counter(t for r in matrix if r['role']==role for t in [r[k] for k in targets]))
write('coverage.csv',matrix)
write('review_history.csv',history)
queue=[]
for r in matrix:
    if r['disposition'].endswith('candidate'):
        continue
    target=next(t for t in targets if r[t]=='partial')
    queue.append(dict(case=r['case'],role=r['role'],task=r['disposition'],
        target=target,unit=r['unit'],scope='check four original regions against two later boxes'
        if r['case']=='C01' else 'check all four targets and mark each visible instance'))
write('verification_queue.csv',queue)
