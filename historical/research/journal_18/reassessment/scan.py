from data import *
boxes=load_boxes()
adj=check_files()
labels=json.loads((S/'reconciliation_821m/classes.json').read_bytes())
roster=[]
for h,x in outside.items():
    r=inv[h]
    group=r['group']
    linked=b.closure([group])
    near=set().union(*(adj[g] for g in linked))-linked
    prev=by_group[group]
    hard=[]
    for label,pool_groups in [('protected',protected),('disputes',dispute_groups),('A/B or designated validation',prev_eval),('earlier paired reserve',reserved-set(pairs)),('pilot',pilot),('current training',base_groups)]:
        if linked & pool_groups:hard.append(label)
    blockers='|'.join(hard)
    code=focus[h]
    box=boxes[h] if h in wanted else []
    types={t for t,*_ in box}
    valid=bool(box) and len(types)==1 and types<=set(labels) and all(0<=a<c<=int(r['width']) and 0<=d<e<=int(r['height']) for t,a,d,c,e in box)
    if code=='2_retained_pairs':
        pair=pairs[group]
        assert x['archive_split']=='train' or x['archive_split'] in ('valid','test')
    direct='|'.join(label for label,pool_groups in [('protected',protected),('old pair',reserved-set(pairs)),('dispute',dispute_groups),('validation',prev_eval),('pilot',pilot),('training',base_groups)] if near & pool_groups)
    roster.append(dict(case=x['id'],pool=code,prior_role=x['status'],source=x['source'],path=x['path'],sha256=h,group=group,
        unit=min(linked),component=min(b.cache[group]),width=r['width'],height=r['height'],archive_split=x['archive_split'],
        archive_class='|'.join(sorted(types)),box_count=len(box),valid_boxes=int(valid),xyxy=json.dumps([p for _,*p in box]),
        augmented=x['explicit_aug'],pair_rank=pairs[group]['review_number'] if code=='2_retained_pairs' else '',
        paired_view=int(code=='2_retained_pairs' and r['path'] in (pair['candidate_image_a'],pair['candidate_image_b'])),
        legacy_exclusion=int(group in b.no_fit),earlier_flag=int(group in b.conflicts),direct=direct,hard=blockers,
        prior_notes=' / '.join(sorted(prev)),older_id=prior[h]['prior_id'],blind_review=earlier.get(h,{}).get('image_id',''),
        B_id=first.get(h,{}).get('id',''),B_role=first.get(h,{}).get('decision',''),prior_draft=draft.get(h,{}).get('xyxy',''),
        protected_warning=int(bool(adj[group] & protected)),linked_old_pair=int(bool(adj[group]&reserved)),
        dispute_warning=int(bool(adj[group] & dispute_groups)),verified_file=int(h in wanted)))
save('screen.csv',roster)
for p in sorted(set(focus.values())-{'carry_prior_hold'}):
    t=[r for r in roster if r['pool']==p]
    print(p,len(t),'valid',sum(r['valid_boxes'] for r in t),'notes',sum(bool(r['prior_notes']) for r in t),'step3',sum(bool(r['blind_review']) for r in t),'strong',Counter(r['hard'] for r in t))
    print('flag,protected warning,disputed warning',Counter((r['earlier_flag'],r['protected_warning'],r['dispute_warning']) for r in t))
print('pair',Counter((r['archive_class'],r['paired_view'],r['valid_boxes']) for r in roster if r['pool']=='2_retained_pairs'))
