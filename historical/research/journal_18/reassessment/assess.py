"""Development-only rule ledger, original source labels retained. No fitting."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,re
D=Path(__file__).resolve().parent
J=D.parent
R=J.parent
S=R/'step8'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (D/name).open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def group(rows,field):
    g=defaultdict(list)
    for r in rows:g[r[field]].append(r)
    return g
def cap(p):
    name=Path(p).name
    m=re.match(r'IMG_(\d{4,5})[_\.]',name)
    if m:return ('serial',int(m[1]))
    m=re.match(r'(?:IMG_)?(2024\d{4})_(\d{6})',name.replace('d',''))
    if m:return m[1],sum(int(m[2][i*2:i*2+2])*n for i,n in enumerate((3600,60,1)))
    return '',0
rows=read(D/'screen.csv')
old=read(J/'candidate_review.csv')
images=read(S/'reconstruction_821j/inventory.csv')
byhash={r['sha256']:r for r in images}
hold=read(J/'dispute_hold.csv')
prior=read(S/'scale_820/review_audit.csv')
withhold=defaultdict(list)
for r in prior:
    for g in r['withhold_groups'].split('|'):withhold[g].append(r['id'])
controls=read(S/'negatives_821l/liu_controls.csv')
held=read(S/'reconciliation_821m/fold_full_held.csv')+read(S/'experiment_b_split/liu_native_review.csv')
labels=json.loads((S/'reconciliation_821m/classes.json').read_bytes())
protected=json.loads((R/'step7/evaluation_lock/manifest_v2.json').read_bytes())
names={r['sha256'] for r in hold+held+controls+old+protected['items']}
guarded={r['group'] for r in images if r['status']=='protected'} | {byhash[r['sha256']]['group'] for r in hold+held if r['sha256'] in byhash}
units=group(rows,'unit')
capture=defaultdict(set)
for r in images:
    if r['group'] in guarded:
        s,i=cap(r['path'])
        if s:capture[s].add(i)
prior_coverage={r['case']:r for r in read(S/'review_815/reviewed_coverage.csv')}
previous={r['sha256']:r for r in json.loads((S/'recovery_821c/strict/allocation.json').read_bytes()) if r['role']=='train'}
extra_flags={r['case']:r['path'] for r in read(S/'feasibility_f/review_paths.csv')}
for row in rows:
    unit=units[row['unit']]
    flags=set()
    for other in unit:
        s,i=cap(other['path'])
        if s and any(abs(k-i)<=(2 if s=='serial' else 30) for k in capture[s]):
            flags.add('protected or dispute capture neighbor')
        if other['group'] in withhold:
            flags.add('named hold '+','.join(withhold[other['group']]))
        if other['older_id'] in extra_flags:
            flags.add('prior scene link '+extra_flags[other['older_id']])
        if other['older_id'] in ('T172','T003','Q02','T198','T187'):
            flags.add('earlier unresolved hold '+other['older_id'])
        if other['hard'] and other['hard'] not in ('current training','pilot'):
            flags.add('group '+other['hard'])
        for k in ('protected','dispute','validation'):
            if k in other['direct'].split('|'): flags.add('similarity '+k)
    row['group_flags']=' / '.join(sorted(flags))
    row['exact_review']=''
    if row['sha256'] in previous:
        t=previous[row['sha256']]
        if t['case'] in prior_coverage and prior_coverage[t['case']]['evidence']=='Correct':
            assert t['target']==row['archive_class'] and json.loads(t['xyxy'])==json.loads(row['xyxy'])
            row['exact_review']=t['case']
    row['source_file']=Path(row['path']).name
# Earlier pilot data can only be considered if historical roles retire for this new study.
# Listed group IDs are manual screen decisions. Never apply one picture's box to a sibling.
opinion={
    'T159':'Small opening visible with interrupted yarns across several orientations. Retain source hole provisionally.',
    'T165':'Dark gap in the knit with smaller neighboring marks. Recheck extent and satellite marks.',
    'T158':'Seam convergence with no clear opening.',
    'T178':'Dark spot without clear separation from the pattern.',
    'T145':'Thin dark surface marks. Cannot establish a hole.',
    'T155':'Unclear weave detail.',
    'T185':'Small mark beside a visible tag. Localization uncertain.',
    'T107':'Local dark patch. Q09 names this family as an exclusion.',
    'T133':'Local marks. Q08 names this family as an exclusion.',
    'V030':'Large dark patch and small edge mark. Preserve archive type provisionally.',
    'V033':'Shading and weave dominate the crop. Class uncertain.',
    'V037':'Very faint linear feature. Class uncertain.',
}
for ids,note in [
 ('T019 T024 V007','Missing portion of a dark button. Keep S16 together.'),
 ('T028 V001','Broken rim by the seam. Keep S18 together.'),
 ('T006 V006','Broken button over seam. Similar crops. Keep S19 together.'),
 ('T020 V004','White button fragment. Keep the two near views together.'),
 ('T025 V008','Damaged button and trim. Keep both views together.'),
 ('T186 T207 V048','Disrupted seam near stitch intersection. Treat S05 as one unit.'),
 ('T200 V051','Stitch irregularity along overlock edge. Keep together.'),
 ('T196 T208 T197 T214 V050','Interrupted overlock stitching. Retain as one S04 unit. V049 has conflicting tear interpretation and stays out.'),
 ('V049','Review image_0165 conflicts between seam failure and tear. Withhold the group.'),
 ('V002 V003','Very dark button with unclear boundaries.'),
 ('V052 V054 T194 T206','Highlights and stitch definition limit localization.'),
 ('T103 T125 T086 T128','Dark marks in grayscale. Prior capture or class issue.'),
 ('T173 T176 T154 T180','Seam or edge context complicates the hole label.'),
 ('T003 T009','Close capture or prior hold. No reassignment.'),
 ('Q03 Q10 Q15','Previous adjudication hold. No propagation.'),
]:
    for cid in ids.split():opinion[cid]=note
select1={'T159','T165'}
select3=set('T019 T024 V007 T028 V001 T006 V006 T020 V004 T025 V008 T186 T207 V048 T200 V051 T196 T208 T197 T214 V050 V030'.split())
def decide(r):
    p=r['pool']
    old_id=r['older_id']
    if p=='carry_prior_hold':return 'unchanged','Prior disposition outside recovery pools.'
    if p=='3_evaluation':return 'keep evaluation','Designated assessment role. No relabeling.'
    if p=='4_pathirana':return 'annotation needed','No complete reference. See Pathirana triage.'
    if p=='3_linked_conflict':return 'keep prior conflict','Reserved-group similarity and unresolved earlier decision.'
    if r['source']!='Islam' or r['valid_boxes']!='1':return 'keep hold','No compatible verified source box.'
    if r['group_flags']:return 'keep group hold',r['group_flags']
    if p=='2_retained_pairs':
        if r['earlier_flag']=='1':return 'preserve earlier review','Earlier screened exclusion still active.'
        if 'pilot' in r['direct']:return 'keep group hold','Old pilot link requires separate review.'
        return 'conditional paired','The family passed the earlier pair screen. The archive crop aligns with a damaged button. Retire prior challenge role first.'
    if p=='1_conflict' and old_id in select1:
        return 'conditional low-detail',opinion[old_id]
    if p in ('3_pilot','3_exposure') and old_id in select3 and r['hard']=='pilot':
        return 'conditional pilot',opinion[old_id]
    return 'keep prior conflict',opinion.get(old_id) or r['prior_notes'] or 'Unresolved label or scene. Retain earlier hold.'
for row in rows:
    row['decision'],row['reason']=decide(row)
    row['visual_note']=opinion.get(row['older_id'],'') if row['pool'] in ('1_conflict','3_pilot','3_exposure') else ''
    row['assignment']='unassigned'
save('decisions.csv',rows)
new=[r for r in rows if r['decision'].startswith('conditional')]
assert not names & {r['sha256'] for r in new}
assert not guarded & {r['group'] for r in new}
assert all(r['verified_file']=='1' and r['valid_boxes']=='1' and not r['group_flags'] for r in new)
assert len(new)==len({r['sha256'] for r in new})
print('Conditional',len(new),len(group(new,'unit')),Counter(r['archive_class'] for r in new),Counter(r['pool'] for r in new))
print('Exact earlier checks',[(r['exact_review'],r['decision']) for r in rows if r['exact_review']])
print('families',sorted({int(r['pair_rank']) for r in new if r['pair_rank']}))
print('deferred',Counter((r['older_id'],r['group_flags']) for r in rows if r['older_id'] in select1|select3 and r not in new))
print('by pool',Counter((r['pool'],r['decision']) for r in rows))
