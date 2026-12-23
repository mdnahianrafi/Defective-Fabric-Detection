"""Reconcile a conditional pool with three common label views. No split is assigned."""
from assess import D,J,R,S,rows,old,group,labels,byhash,read,save,protected,hold,controls,new
from collections import Counter
import json,itertools

config=json.loads((J/'design.json').read_bytes())
assert config['training_enabled'] is False and config['approved_training_manifests'] is None
course=read(J/'runs.csv')
assert len(course)==18 and all(k['status']=='BLOCKED' for k in course)
assert set((r['model'],int(r['seed']),r['arm']) for r in course)==set(itertools.product(config['models'],config['seeds'],config['arms']))
info={r['sha256']:r for r in read(S/'reconciliation_821m/fold_full_train.csv')}
extra={r['sha256']:r for r in new}
assert set(extra).isdisjoint(info)
assert len({r['sha256'] for r in hold})==152
assert {r['sha256'] for r in hold if r['status']=='disputed'}=={r['sha256'] for r in read(S/'reconciliation_821m/sample_comparison.csv')}
protections=protected['fit_and_tuning_exclusions']
held_pathirana=read(S/'reconciliation_821m/fold_full_held.csv')
held_liu=[r for r in read(S/'experiment_b_split/liu_native_review.csv') if r['pool']=='Liu clean test candidate']
exclude_hash={r['sha256'] for r in held_pathirana+held_liu+hold+controls+protected['items']}
assert len(hold)==152 and len(controls)==199 and len(protected['items'])==128
forbidden={r['pixel_sha256'] for r in read(R/'step2/provisional_groups.csv') if r['sha256'] in exclude_hash}
pix={r['sha256']:r['pixel_sha256'] for r in read(R/'step2/provisional_groups.csv')}
bad_groups=set(protections['groups'])|{byhash[h]['group'] for h in exclude_hash if h in byhash}
bad_units={r['unit'] for r in hold+read(S/'reconciliation_821m/fold_full_held.csv')}
bad_groups.update(r['group'] for r in controls)
# Preserve every older review component. Record extra warnings through the additional pair links.
parent={}
def find(v):
    parent.setdefault(v,v)
    if parent[v]!=v:parent[v]=find(parent[v])
    return parent[v]
def join(u,v):
    x,y=sorted((find(u),find(v)))
    parent[y]=x
inventory=read(S/'scale_820/inventory.csv')
lookup={r['path']:r['group'] for r in inventory}
for r in read(S/'scale_820/similarity.csv')+read(D/'pair_similarity.csv'):
    join(r['left'],r['right'])
for r in old+new:
    g=lookup[r['path']]
    join(g,r['unit'])
    join(g,r['component'])
for r in rows:
    join(r['group'],r['unit'])
    join(r['group'],r['component'])
new_links={find(r['group']) for r in new}
risk={find(g) for g in bad_groups}
manifest=[]
boxes=[]
for r in old+new:
    h=r['sha256']
    x=extra.get(h) or info.get(h)
    g=lookup[r['path']]
    src=r['source']
    is_new=h in extra
    target=r['archive_class'] if is_new else r['target']
    role='shared' if is_new else r['proposed_use']
    w,height=(int(x['width']),int(x['height'])) if x else (420,570)
    rect=json.loads(x['xyxy']) if x else []
    assert (len(rect)==0)==(target=='background')
    assert h not in exclude_hash and pix[h] not in forbidden and g not in bad_groups and r['unit'] not in bad_units
    assert r['path'] not in protections['local_paths']
    assert protections['islam_capture_series'] not in r['path']
    if is_new:
        assert r['hard'] in ('','pilot') and not r['group_flags']
        assert r['archive_class'] in labels and r['source']=='Islam'
    manifest.append(dict(case=r['case'],sha256=h,source=src,path=r['path'],width=w,height=height,
        group=g,unit=r['unit'],review_component=find(g),linked_to_hold=int(find(g) in risk),
        train_side_review=int(find(g) in new_links),target=target,boxes=len(rect),proposed_use=role,
        origin=r['pool'] if is_new else 'previous',evidence=(r['exact_review'] or 'archive and visual screen') if is_new else r['evidence'],
        requirement=r['decision'] if is_new else 'existing checks pending',approved=0))
    for a,d,c,e in rect:
        assert 0<=a<c<=w and 0<=d<e<=height
        idx=labels.index(target)
        cx,cy,bw,bh=(a+c)/(2*w),(d+e)/(2*height),(c-a)/w,(e-d)/height
        converted=[(cx-bw/2)*w,(cy-bh/2)*height,(cx+bw/2)*w,(cy+bh/2)*height]
        assert max(abs(q-t) for q,t in zip(converted,[a,d,c,e]))<1e-5
        boxes.append(dict(case=r['case'],target=target,yolo_id=idx,cx=cx,cy=cy,nw=bw,nh=bh,
                          coco_id=idx+1,x=a,y=d,width=c-a,height=e-d,x2=c,y2=e))
previous=read(J/'box_crosswalk.csv')
old_ids={r['case'] for r in old}
assert [{k:str(v) for k,v in r.items()} for r in boxes[:len(previous)]]==previous
assert len({r['case'] for r in manifest})==len({pix[r['sha256']] for r in manifest})==len(manifest)
assert len(manifest)==len(old)+len(new)
assert not {r['sha256'] for r in read(D/'pathirana_review.csv')} & {r['sha256'] for r in manifest}
save('expanded_candidates.csv',manifest)
save('expanded_boxes.csv',boxes)
risk_by_case={r['case']:r['linked_to_hold'] for r in manifest}
for r in new:
    r['indirect_warning']=risk_by_case[r['case']]
save('conditional_additions.csv',new)
for key,name in [(0,'priority'),(1,'indirect')]:
    sample=[r for r in new if r['indirect_warning']==key]
    save(name+'_additions.csv',sample)
    ids={r['case'] for r in sample}
    assert not ids & old_ids
    if key==0:
        save('priority_candidates.csv',[r for r in manifest if r['origin']=='previous' or r['case'] in ids])
        save('priority_boxes.csv',[r for r in boxes if r['case'] in ids or r['case'] in old_ids])
save('disputed_only.csv',[r for r in hold if r['status']=='disputed'])
save('related_hold.csv',[r for r in hold if r['status']!='disputed'])
counts=Counter(r['proposed_use'] for r in manifest)
assert counts['diverse_only']==config['contrast_slots'] and counts['shared']==len(manifest)-config['contrast_slots']
for r in course:
    r['shared_candidates']=counts['shared']
    r['planned_before_validation']=len(manifest)
    r['unfilled_control_slots']=config['contrast_slots'] if r['arm']=='baseline' else 0
    r['status']='BLOCKED'
save('conditional_runs.csv',course)
omitted=sum(t['indirect_warning'] for t in new)
for r in course:
    r['shared_candidates']-=omitted
    r['planned_before_validation']-=omitted
save('priority_runs.csv',course)
support=[]
for target in labels+['background']:
    subset=[r for r in manifest if r['target']==target]
    support.append(dict(target=target,prior=sum(r['origin']=='previous' for r in subset),
        conditional=sum(r['origin']!='previous' for r in subset),total=len(subset),
        boxes=sum(r['boxes'] for r in subset),recorded_units=len(group(subset,'unit')),
        warning_components=len(group(subset,'review_component'))))
save('support.csv',support)
for code,items in group(rows,'pool').items():
    if code!='carry_prior_hold':save(code+'.csv',[{k:v for k,v in r.items() if k!='indirect_warning'} for r in items])
print('Roster',len(manifest),'boxes',len(boxes),'units added',len(group(new,'unit')),'new warnings',Counter((r['linked_to_hold'],r['train_side_review']) for r in manifest if r['origin']!='previous'))
print('conditional group impact',Counter((r['linked_to_hold'],r['train_side_review']) for r in manifest))
