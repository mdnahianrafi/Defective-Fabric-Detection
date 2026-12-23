"""Validate the first human review and produce advisory records only."""
import base64
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
def table(name):
    with (D/name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

def save(name, records):
    with (D/name).open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

raw=(D/'step_8_6_review.json').read_bytes()
if hashlib.sha256(raw).hexdigest()!='dd357a057878635d1e784b38af592bd1dda1c511d13f370947b4eadd0ea323a9':
    raise ValueError('Review changed. Version separately.')
doc=json.loads(raw)
html=(D/'PRIORITY_12.html').read_text(encoding='utf-8')
cases=json.JSONDecoder().raw_decode(html.split('const data=',1)[1])[0]['Priority label questions']
answers=doc['answers']
if doc['version']!='8.6-r1' or len(answers)!=12 or set(answers)!={x['id'] for x in cases}:
    raise ValueError('Incorrect review batch')
evidence=json.loads((D/'evidence.json').read_bytes())['review']
reps=table('representatives.csv')
bygroup={r['group']:r['id'] for r in reps}
links={r['case']:r for r in table('scene_groups.csv')}
actions={
    'R1061':'Keep H36 on hold. Check button extent before any reclassification.',
    'R1017':'Compare both archive openings against T170. No reviewer coordinates.',
    'R1006':'Exclude V041 from hole validation pending tear extent and group review.',
    'R1059':'Keep arrow-marked H50 excluded. Earlier boxes mark different regions.',
    'R1038':'Retain tear candidate outside hole class. Verify rupture boundary.',
    'R1044':'Reconcile prior tear box with hole extent. H06 remains held.',
    'R0106':'Review hole extent versus archive color label. Retain hold.',
    'R0214':'Four human regions versus two archive regions. Check V032 separately.',
    'R0219':'Check both openings against appearance marks. Retain hold.',
    'R1052':'Review two prior button boxes as stain candidates. Do not auto-convert.',
    'R1001':'Keep separate from stain positives. Verify hole region in Pathirana.',
    'R1064':'Record target absence only. Do not certify clean fabric.'}
out=[]
for c in cases:
    k=c['id']
    a=answers[k]
    r=evidence[k[1:]]
    if a['choice'] not in {'Stain','Hole','Tear','Broken button','No visible target'}:
        raise ValueError(k)
    image=(D.parents[2]/'Dataset Images/Dataset_for_Model'/r['path']).read_bytes()
    if base64.b64decode(c['photos'][0]['url'].split(',',1)[1],validate=True)!=image:
        raise ValueError('Image mismatch '+k)
    out.append(dict(case=k,source=r['source'],image_sha256=hashlib.sha256(image).hexdigest(),
                    group=r['group'],role=r['split_status'],representative=bygroup.get(r['group'],''),
                    archive=r['reference'],prior_verdict=r['verdict'],prior_boxes=r['box_labels'],
                    latest_choice=a['choice'],note=a['note'],action=actions[k]))
save('priority_decisions.csv',out)
affected={r['representative']:r['case'] for r in out if r['representative'].startswith(('T','V'))}
proposal=[]
for rep in reps:
    k=rep['id']
    if k.startswith('H'):
        continue
    link=links.get(k,{})
    proposal.append(dict(case=k,original_group=rep['group'],pilot_role='train' if k.startswith('T') else 'validation',
                         proposed_unit=link.get('cluster',rep['group']),scene_action=link.get('proposal','unflagged'),
                         priority_recheck=affected.get(k,''),use='development_only'))
save('proposed_group_constraints.csv',proposal)
cross={r['proposed_unit'] for r in proposal if r['pilot_role']=='train'} & {r['proposed_unit'] for r in proposal if r['pilot_role']=='validation'}
print(Counter(x['latest_choice'] for x in out),affected,len(proposal),len(cross),'potential cross-role clusters')
