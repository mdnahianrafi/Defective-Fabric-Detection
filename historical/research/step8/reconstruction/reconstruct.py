"""Proposed development allocation only. No training exports or overwriting labels."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json

D=Path(__file__).resolve().parent
R=D.parent/'reconciliation'
ROOT=D.parents[1]
P=D.parent/'expanded'


def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(name, records):
    with (D/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def main():
    if not __debug__:
        raise RuntimeError('Use assertions')
    lock=ROOT/'step7/evaluation_lock/manifest_v2.json'
    assert digest(lock)==read(ROOT/'methodology/multiclass_v1/protocol.json')['reference_sha256']
    assert digest(P/'assignments.json')=='db8d256a5c9ca839b10187c69d0f94f046b00420c6d3e839cd88d5fb0ce3d5d7'
    ref=read(lock)
    e=ref['fit_and_tuning_exclusions']
    blocked=set(e['groups'])|set(read(P/'auxiliary_holds.json'))|set(read(D.parent/'initial_positive_only/similarity_holds.json'))
    blocked.update(x['provisional_family'] for x in rows(ROOT/'step7/islam_pair_feasibility/candidate_pairs.csv'))
    base=ROOT.parent/ref['source_roots']['local_dataset']
    inventory={r['path']:r for r in rows(ROOT/'step2/provisional_groups.csv')}
    pixels={r['pixel_sha256'] for r in inventory.values() if r['path'] in e['local_paths']}
    evidence=read(R/'evidence.json')['review']
    reviewed={x['group']:x for x in rows(R/'review_actions.csv')}
    decisions=rows(R/'priority_decisions.csv')
    submitted=read(R/'step_8_6_review.json')['answers']
    assert len(decisions)==len(submitted)==12 and len(reviewed)==80
    by_group={x['group']:x for x in decisions}
    reg=read(D/'registration.json')
    proposal=[]
    for row in decisions:
        k=row['case'][1:]
        view=evidence[k]
        assert row['latest_choice']==submitted[row['case']]['choice'] and view['group']==row['group']
        assert digest(base/view['path'])==row['image_sha256']
        proposal.append(dict(case=row['case'],source=row['source'],group=row['group'],choice=row['latest_choice'],
                             reviewed_path=view['path'],human_regions=json.dumps(view['human']),archive_regions=json.dumps(view['source_boxes']),
                             status='review_only',instruction=row['action']))
    save('review_overrides.csv',proposal)
    pilot=read(P/'assignments.json')
    classes=read(P/'summary.json')['classes']
    holes={x['id']:x['visual_screen'] for x in rows(R/'hole_screen.csv')}
    neighbors={v for x in rows(R/'near_names.csv') for v in (x['val'],x['train'])}
    records=[]

    def add(k,source,g,unit,path,label,role,hold,boxes):
        info=inventory[path]
        assert digest(base/path)==info['sha256']
        assert g not in blocked and path not in e['local_paths'] and info['sha256'] not in e['exact_image_sha256']
        assert info['pixel_sha256'] not in pixels
        records.append(dict(case=k,source=source,group=g,unit=unit,path=path,sha256=info['sha256'],
                            pixel_hash=info['pixel_sha256'],reference_label=label,
                            review_choice=by_group.get(g,{}).get('latest_choice',''),
                            proposal='hold' if hold else role,hold_reason=' | '.join(hold),
                            original_box_count=boxes,authorized_for_fit='no'))

    for c in rows(R/'proposed_group_constraints.csv'):
        k=c['case']
        x=pilot['shared' if k[0]=='T' else 'validation'][int(k[1:])-1]
        g=x['group']
        assert g==c['original_group'] and len(set(x['class_ids']))==1
        label=classes[x['class_ids'][0]]
        hold=[]
        if c['scene_action']!='unflagged':
            hold.append('scene '+c['proposed_unit'])
        if k in neighbors:
            hold.append('possible capture neighbor')
        if label in ('Button_hike','Color_defect'):
            hold.append('inactive definition')
        if label=='Hole' and holes[k]!='opening_candidate':
            hold.append(holes[k])
        if g in reviewed:
            hold.append('resolve '+reviewed[g]['image'])
        if c['priority_recheck']:
            r=reg[c['priority_recheck'][1:]]
            assert r['pilot']==x['path'] and r['original']==x['boxes']
            hold.append('check transformed instance coverage')
        add(k,'Islam',g,c['proposed_unit'],x['path'],label,c['pilot_role'],hold,len(x['boxes']))

    # No group crosses roles. Keep only one preselected review per suspected stain cluster.
    aliases={'1027':'1016','1008':'0136'}
    for k,x in sorted(evidence.items()):
        if x['source']!='Pathirana':
            continue
        group=x['group']
        assert group==inventory[x['path']]['group_id']
        reason=reviewed[group]['proposed_action']
        hold=[]
        if reason not in ('stain_candidate','retain_prior_review'):
            hold.append(reason)
        if k in aliases:
            hold.append('possible alternate of R'+aliases[k])
        label='stain_candidate' if x['reference']=='stain' else 'reviewed_negative'
        add('R'+k,'Pathirana',group,'P'+aliases.get(k,k),x['path'],label,'train',hold,len(x['human']))
    for label in ('stain_candidate','reviewed_negative'):
        units=[r for r in records if r['source']=='Pathirana' and r['reference_label']==label and r['proposal']=='train']
        units.sort(key=lambda x: hashlib.sha256(('20261213/'+x['unit']).encode()).hexdigest())
        for r in units[:max(1,round(.2*len(units)))]:
            r['proposal']='validation'
    assert len(records)==303 and len(set(x['case'] for x in records))==303
    for field in ('group','unit','sha256','pixel_hash','path'):
        vals=[r[field] for r in records if r['proposal']!='hold']
        assert len(vals)==len(set(vals)),field
    active={r['case']:r['proposal'] for r in records if r['proposal']!='hold'}
    for r in rows(R/'geometry.csv'):
        if int(r['points'])>=8 and r['a'] in active and r['b'] in active:
            assert active[r['a']]==active[r['b']]
    save('development_draft.csv',records)
    summary=[]
    for source,label in sorted({(r['source'],r['reference_label']) for r in records}):
        counts=Counter(r['proposal'] for r in records if r['source']==source and r['reference_label']==label)
        summary.append(dict(source=source,label=label,train=counts['train'],validation=counts['validation'],hold=counts['hold']))
    save('counts.csv',summary)
    print(Counter(r['proposal'] for r in records))


if __name__=='__main__':
    main()
