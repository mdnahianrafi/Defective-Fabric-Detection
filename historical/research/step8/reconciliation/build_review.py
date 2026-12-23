"""Assemble read-only decision aids. No labels or experiment memberships are overwritten."""
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote, unquote
from base64 import b64encode
import json
from evidence import HERE, ROOT, rows, read, write, CLASSES, annotations, sha256


def photo(path, label, archive, human=(), w=640, h=640):
    assert path and '..' not in path and not Path(path).is_absolute()
    return dict(url='../../../Dataset%20Images/Dataset_for_Model/'+quote(path),name=label,
                source=archive,review=human,w=w,h=h)


def main():
    if not __debug__:
        raise RuntimeError('Checks required')
    facts=read(HERE/'evidence.json')
    review=facts['review']
    notes={r['id']:r for r in rows(HERE/'review_notes.csv')}
    reps={r['id']:r for r in rows(HERE/'representatives.csv')}
    assert len(reps)==347
    links=defaultdict(list)
    for r in rows(HERE/'similarity_links.csv'):
        links[r['id']].append(r)
    stats=rows(HERE/'geometry.csv')
    assert len(stats)==len({(x['a'],x['b']) for x in stats})==19575
    cross=[r for r in stats if r['a'].startswith('V') and r['b'].startswith('T')]
    assert len(cross)==54*215
    geometry={(r['a'],r['b']):r for r in stats}
    sources={r['path']:r for r in rows(ROOT/'step5/islam_matches.csv')}
    archive=annotations()
    def picture(k):
        p=reps[k]['path']
        assert reps[k]['group']==sources[p]['screened_group']
        boxes=[[CLASSES[i],*arr] for i,arr in archive[sources[p]['member']]]
        return photo(p,k,boxes)

    human_queue=[]
    records=[]
    for k,r in sorted(review.items()):
        if k in notes:
            assert r['path']
            c=notes[k]
        elif r['path']:
            assert r['reference']=='defect_free' and r['verdict']=='no_visible_defect'
            c=dict(proposal='retain_prior_review',observation='No new issue at overview scale. Keep the human judgment subject to coverage and group checks.')
        else:
            c=dict(proposal='preserve_exclusion',observation='Metadata only. Screened exposure or v2 exclusion. No reassignment.')
        row={field:r[field] for field in ['image','source','group','split_status','reference','verdict','box_labels','pilot_relation']}
        row.update(proposed_action=c['proposal'],reason=c['observation'],review_box_best_iou='|'.join(map(str,r['best_iou'])))
        records.append(row)
        if r['path']:
            hint = f"Source: {r['reference']}. Prior review: {r['verdict']} {r['box_labels']}. {c['observation']}"
            human_queue.append(dict(id='R'+k,note=hint,photos=[
                photo(r['path'],'Review '+k,r['source_boxes'],r['human'],r['width'],r['height'])]))
    assert len(human_queue)==62 and set(notes)<=set(review)
    write('review_actions.csv',records)

    pairs=rows(HERE/'scene_notes.csv')
    groups={}
    scene_rows=[]
    for i,r in enumerate(pairs,1):
        members=r['members'].split()
        for k in members:
            assert k in reps and k not in groups
            groups[k]=f'S{i:02}'
            scene_rows.append(dict(cluster=groups[k],case=k,group=reps[k]['group'],proposal=r['assessment'],reason=r['reason']))
    write('scene_groups.csv',scene_rows)
    assert all(groups[r['a']]==groups[r['b']] for r in cross if int(r['points'])>=8)
    for entry in facts['scene'].values():
        assert len(entry['paths'])==1
    def pair(a,b):
        row=geometry.get((a,b)) or geometry.get((b,a))
        text=f"{row['points']} distinct aligned locations. {row['outside_boxes']} outside both padded boxes. " if row else ''
        if a in groups and groups[a]==groups.get(b):
            text+=pairs[int(groups[a][1:])-1]['reason']
        return dict(id=a+' / '+b,photos=[picture(a),picture(b)],note=text)
    highlighted=[('V019','T073'),('V019','T042'),('V004','T020'),('V007','T024'),('V008','T025'),
                 ('V024','T101'),('V049','T196'),('V048','T207'),('V051','T200'),('V042','T144'),
                 ('V046','T182'),('V046','H11'),('T161','H35'),('H01','H16'),('H10','H57'),
                 ('H01','V012'),('H49','T160'),('H75','T107'),('H75','T146')]
    candidates=highlighted+[(r['a'],r['b']) for r in cross if int(r['points'])>=8]
    candidates += [(r['val'],r['train']) for r in rows(HERE/'near_names.csv')]
    cases=[pair(a,b) for a,b in dict.fromkeys(candidates)]
    triage=read(HERE/'triage.json')
    kind={k:category for category,ids in triage.items() for k in ids.split()}
    assert set(kind)=={k for k,r in reps.items() if r['source_hole']=='1'}
    assert len(kind)==sum(len(ids.split()) for ids in triage.values())==130
    hole_rows=[]
    holes={r['id']:r for r in facts['holes']}
    for k in sorted(kind):
        r=reps[k]
        matched=links[k]
        counts=Counter(x['role'] for x in matched)
        hole_rows.append(dict(id=k,group=r['group'],scene_watch=groups.get(k,''),visual_screen=kind[k],
                              status='retain_hold' if k in holes else 'development_only',
                              earlier_review=holes[k]['review'] if k in holes else '|'.join(x['image'] for x in review.values() if x['group']==r['group']),
                              held_variants=len(holes[k]['paths']) if k in holes else '',
                              links_v2=counts['excluded_v2'] if k in holes else '',
                              links_screened=counts['screened'] if k in holes else '',
                              links_pilot=counts['shared']+counts['validation'] if k in holes else '',
                              links_other_held=counts['auxiliary_hold'] if k in holes else '',
                              path=r['path']))
    write('hole_screen.csv',hole_rows)
    # Do not make the user review a representative twice when its exact file is already included.
    seen={r['path'] for r in review.values() if r['path']}
    extra=[dict(id=k,photos=[picture(k)],note='Preliminary screen only. '+kind[k].replace('_',' ')+'.')
           for k in sorted(kind) if reps[k]['path'] not in seen]
    first=['1061','1017','1006','1059','1038','1044','0106','0214','0219','1052','1001','1064']
    batch={r['id'][1:]:r for r in human_queue}
    stain_pairs=[dict(id='R'+a+' / R'+b,photos=batch[a]['photos']+batch[b]['photos'],
                      note='Compare the mark and surrounding weave. A similar stain outline alone cannot establish identity.')
                 for a,b in [('1016','1027'),('0136','1008')]]
    queues={'Priority label questions':[batch[k] for k in first],
            'Scene comparisons':cases,
            'Stain comparisons':stain_pairs,
            'Other development reviews':[v for k,v in batch.items() if k not in first],
            'Additional hole representatives':extra}
    ids=[r['id'] for q in queues.values() for r in q]
    assert len(set(ids))==len(ids)
    template=(HERE/'review_template.html').read_text(encoding='utf-8')
    page=template.replace('__DATA__',json.dumps(queues).replace('</','<\\/'))
    (HERE/'REVIEW.html').write_text(page,encoding='utf-8')
    priority = {'Priority label questions':queues['Priority label questions']}
    for case in priority['Priority label questions']:
        for item in case['photos']:
            raw = (HERE/unquote(item['url'])).read_bytes()
            assert raw.startswith(b'\xff\xd8')
            item['url']='data:image/jpeg;base64,'+b64encode(raw).decode('ascii')
    portable=template.replace('__DATA__',json.dumps(priority).replace('</','<\\/'))
    portable=portable.replace('Source paths require this file to stay in the project folder.', 'All 12 original photographs are embedded.')
    portable=portable.replace('Open the HTML file in its original project folder.', 'Open the standalone file in Chrome.')
    (HERE/'PRIORITY_12.html').write_text(portable,encoding='utf-8')
    # This reports vulnerability to suspected links, never a corrected split.
    pilot=read(HERE.parent/'expanded/assignments.json')
    for k,r in reps.items():
        if not k.startswith('H'):
            assert pilot['shared' if k.startswith('T') else 'validation'][int(k[1:])-1]['path']==r['path']
    counts=[]
    for i,label in enumerate(CLASSES):
        keys={f'V{j:03}' for j,r in enumerate(pilot['validation'],1) if i in r['class_ids']}
        cautious={k for k in keys if k in groups}
        strong={k for k in cautious if pairs[int(groups[k][1:])-1]['assessment']=='keep_together'}
        counts.append(dict(label=label,pilot=len(keys),keep_together=len(strong),review_only=len(cautious-strong),
                           outside_watch=len(keys-cautious),watch_ids=' '.join(sorted(cautious))))
    write('validation_sensitivity.csv',counts)
    print({k:len(v) for k,v in queues.items()})
    print('Hold screen',Counter(kind[k] for k in holes))
    print('Targeted geometry',len([r for r in cross if int(r['points'])>=8]))
    print('Distinct held groups with pilot links',len({r['id'] for r in hole_rows if r['links_pilot']}))
    print('Distinct held groups with v2 or screened links',len({r['id'] for r in hole_rows if r['links_v2'] or r['links_screened']}))


if __name__=='__main__':
    main()
