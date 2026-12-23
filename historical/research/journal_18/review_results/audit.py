"""Reconcile completed photo reviews for development planning. No training or label changes."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import io
import json
from urllib.parse import quote, unquote

from PIL import Image

D = Path(__file__).resolve().parent
J = D.parent
A = J / 'reassessment'
R = J.parent
S = R / 'step8'
PHOTOS = R.parent / 'Dataset Images' / 'Dataset_for_Model'
DIGESTS = {
    'Islam': '0fef6bae58f8d1b01ab112fd430530507f0aa6c550cc907ea3aef51da002bbd5',
    'Pathirana': '6b84441e8c4b816f9346990de1015fd6ed335fdae77ac5569d64b488ff46cbb4',
}
TYPES = {'Stain':'visible_stain', 'Tear':'tear', 'Hole':'hole', 'Sewing error':'sewing_error',
         'Broken button':'broken_button', 'Foreign yarn':'foreign_yarn', 'Button hike':'button_hike',
         'Color defect':'color_defect'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (D / name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def iou(a, b):
    def area(x):
        return (x[2]-x[0]) * (x[3]-x[1])
    inter = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0, min(a[3],b[3])-max(a[1],b[1]))
    return inter / (area(a)+area(b)-inter)


def match(boxes, refs):
    """Maximize the number of distinct pairs at IoU >= .50, then summed IoU."""
    @lru_cache(None)
    def solve(i, used):
        if i == len(boxes):
            return 0, 0., ()
        best = solve(i+1, used)
        for j, ref in enumerate(refs):
            score = iou(boxes[i], ref)
            if score < .5 or used & (1 << j):
                continue
            n, total, pairs = solve(i+1, used | (1 << j))
            option = (n+1, total+score, ((i,j),)+pairs)
            if option[:2] > best[:2]:
                best = option
        return best
    return dict(solve(0,0)[2])


def check_answers(name, expected):
    raw = (D / (name + '_review.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGESTS[name]
    export = json.loads(raw)
    html = (A / (name + '.html')).read_text(encoding='utf8')
    page, _ = json.JSONDecoder().raw_decode(html.split('const photos=',1)[1])
    answers = export['answers']
    assert export['step'] == 'journal18_' + name
    assert len(page) == len(answers) == len(expected)
    assert {x['id'] for x in answers} == set(expected)
    for p, x in zip(page, answers, strict=True):
        assert all(p[k] == x[k] for k in ('id','sha256','width','height'))
        r = expected[x['id']]
        assert (A / unquote(p['src'])).resolve() == (PHOTOS / r['path']).resolve()
        assert r['sha256'] == x['sha256'] and (int(r['width']),int(r['height'])) == (x['width'],x['height'])
        assert p['hints'] == [[round(c) for c in b] for b in json.loads(r['xyxy'])]
        assert isinstance(x['assisted'],bool) and (not x['assisted'] or p['hints'])
        assert x['decision'] in ('No visible defect','Visible defects','Uncertain')
        assert x['decision']=='Uncertain' or bool(x['boxes']) == (x['decision']=='Visible defects')
        for b in x['boxes']:
            assert b['type'] in TYPES and all(type(v) is int for v in b['xyxy'])
            a,y,c,d = b['xyxy']
            assert 0 <= a < c <= x['width'] and 0 <= y < d <= x['height']
    return {x['id']:x for x in answers}


def graph_guard(decisions, expanded):
    """Replay the broad grouping used in reassessment, extending flags to Pathirana."""
    inv = read(S / 'scale_820/inventory.csv')
    pos = {x['path']:x['group'] for x in inv}
    hold = read(J / 'dispute_hold.csv')
    controls = read(S / 'negatives_821l/liu_controls.csv')
    lock = json.loads((R / 'step7/evaluation_lock/manifest_v2.json').read_bytes())
    assessment = read(S / 'reconciliation_821m/fold_full_held.csv')
    assessment += [x for x in read(S / 'experiment_b_split/liu_native_review.csv')
                   if x['pool']=='Liu clean test candidate']
    assert Counter(x['status'] for x in hold) == {'disputed':30, 'disputed unit sibling':122}
    assert len(controls)==199 and len(lock['items'])==128
    excluded = {x['sha256'] for x in hold + controls + lock['items'] + assessment}
    bad = {x['group'] for x in inv if x['sha256'] in excluded or x['status']=='protected'}
    bad.update(lock['fit_and_tuning_exclusions']['groups'])
    parent = {}

    def root(x):
        parent.setdefault(x,x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a,b):
        lo,hi = sorted((root(a),root(b)))
        parent[hi] = lo

    for e in read(S / 'scale_820/similarity.csv') + read(A / 'pair_similarity.csv'):
        join(e['left'],e['right'])
    for x in list(decisions.values()) + read(J / 'candidate_review.csv'):
        join(pos[x['path']],x['unit'])
        join(pos[x['path']],x['component'])
    risk = {root(g) for g in bad}
    for r in expanded:
        assert root(r['group']) == r['review_component']
        assert int(r['linked_to_hold']) == (root(r['group']) in risk)
    return {g:root(g) for g in pos.values()}, risk, bad, excluded


def compare(r, source, answer):
    refs = json.loads(r['xyxy'])
    boxes = [b['xyxy'] for b in answer['boxes']]
    classes = [TYPES[b['type']] for b in answer['boxes']]
    prior_type = r.get('archive_class','') if source=='Islam' else ''
    matches = match(boxes,refs)
    prior_overlap = max((iou(a,b) for a,b in combinations(refs,2)), default=0)
    details = []
    for i, (x,y,u,v) in enumerate(boxes):
        j = matches.get(i)
        details.append(dict(case=r['case'],source=source,review_box=i+1,label=classes[i],
            x1=x,y1=y,x2=u,y2=v,short_side=min(u-x,v-y),
            touches_edge=int(x==0 or y==0 or u==int(r['width']) or v==int(r['height'])),
            matched_reference=j+1 if j is not None else '',
            match_iou=round(iou(boxes[i],refs[j]),6) if j is not None else '',
            best_iou=round(max(iou(boxes[i],q) for q in refs),6) if refs else ''))
    flags = []
    for b in details:
        if b['short_side'] < 8:
            flags.append('short side under 8 px on box ' + str(b['review_box']))
    for a,b in combinations(boxes,2):
        if a == b:
            flags.append('duplicate')
        elif any(p[0]<=q[0] and p[1]<=q[1] and p[2]>=q[2] and p[3]>=q[3] for p,q in ((a,b),(b,a))):
            flags.append('nested')
        elif iou(a,b)>=.5:
            flags.append('overlap')
    if answer['decision'] != 'Visible defects':
        status = 'no visible defect' if answer['decision']=='No visible defect' else 'uncertain'
    elif source == 'Islam' and set(classes)!={prior_type}:
        status = 'class disagreement'
    elif source == 'Islam' and not (len(matches)==len(boxes)==len(refs)):
        status = 'box disagreement'
    elif flags:
        status = 'geometry check'
    elif source == 'Islam':
        status = 'assisted agreement' if answer['assisted'] else 'agreement'
    else:
        status = 'stain proposal'
    out = dict(case=r['case'],source=source,decision=answer['decision'],assisted=int(answer['assisted']),
        source_label=prior_type,reference_kind='archive' if source=='Islam' else r['evidence'],
        reference_boxes=len(refs),review_boxes=len(boxes),review_types=' | '.join(classes),
        matched_geometry=len(matches),full_geometry=int(len(matches)==len(boxes)==len(refs)) if refs else '',
        warnings=' | '.join(flags),reference_max_pair_iou=round(prior_overlap,6),status=status)
    return out, details


def build_viewer(results, ledger, queue):
    by_case = {r['case']:r for r in ledger}
    references = {r['case']:r for items in queue.values() for r in items}
    answers = {x['id']:x for source in queue for x in
               json.loads((D/(source+'_review.json')).read_bytes())['answers']}
    photos = []
    for item in results:
        k = item['case']
        r = references[k]
        flagged = item['status'] not in ('agreement','assisted agreement','stain proposal')
        photos.append(dict(**item,flagged=flagged,reason=by_case[k]['review_queue'],
           src=quote('../../../Dataset Images/Dataset_for_Model/'+r['path']),
           prior=json.loads(r['xyxy']),submitted=answers[k]['boxes']))
    photos.sort(key=lambda x:(not x['flagged'],x['source'],x['case']))
    page = (D/'compare_template.html').read_text(encoding='utf-8')
    payload = json.dumps(photos, separators=(',',':')).replace('<',r'\u003c')
    (D/'Compare.html').write_text(page.replace('__PHOTOS__',payload),encoding='utf-8')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    cfg = json.loads((J/'design.json').read_bytes())
    assert cfg['training_enabled'] is False and cfg['approved_training_manifests'] is None
    runs = read(J/'runs.csv')
    assert len(runs)==18 and all(r['status']=='BLOCKED' for r in runs)
    decisions = {x['case']:x for x in read(A/'decisions.csv')}
    expanded = read(A/'expanded_candidates.csv')
    previous = [r for r in expanded if r['origin']=='previous']
    assert len(previous)==991 and sum(r['target']=='background' for r in previous)==90
    components, risk, bad, excluded = graph_guard(decisions,expanded)
    queue = {
        'Islam':read(A/'priority_additions.csv'),
        'Pathirana':[x for x in read(A/'pathirana_review.csv') if not x['hold']]
    }
    assert len(queue['Islam'])==42 and len(queue['Pathirana'])==60
    hashes = {r['sha256'] for rows in queue.values() for r in rows}
    assert len(hashes)==102 and hashes.isdisjoint(excluded | {x['sha256'] for x in previous})
    pixels = {x['sha256']:x['pixel_sha256'] for x in read(R/'step2/provisional_groups.csv')}
    unique = {pixels[h] for h in hashes}
    assert len(unique)==102 and unique.isdisjoint({pixels[h] for h in excluded if h in pixels})
    assert unique.isdisjoint({pixels[x['sha256']] for x in previous})
    results, boxes, ledger = [], [], []
    supported = {'agreement','assisted agreement','previous confirmation','stain proposal'}
    for source, rows in queue.items():
        expected = {x['case']:x for x in rows if not x.get('exact_review')}
        answers = check_answers(source, expected)
        for r in rows:
            k = r['case']
            base = decisions[k]
            assert all(r[key]==base[key] for key in ('sha256','group','path','width','height'))
            assert r['group'] not in bad and not base['group_flags']
            raw = (PHOTOS / r['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r['sha256']
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                assert im.size == (int(r['width']), int(r['height']))
                assert im.getexif().get(274,1)==1
            if k in answers:
                item, details = compare(r,source,answers[k])
                results.append(item)
                boxes.extend(details)
                status = item['status']
            else:
                assert source=='Islam' and r['exact_review']
                status = 'previous confirmation'
            component = components[r['group']]
            ledger.append(dict(case=k,source=source,sha256=r['sha256'],path=r['path'],
                unit=base['unit'],possible_family=r.get('compare',''),component=component,
                indirect=int(component in risk),archive_split=base['archive_split'],
                previous_review=r.get('exact_review',''),prior_role=base['prior_role'],status=status,
                same_unit_in_previous=' '.join(x['case'] for x in previous if x['unit']==base['unit']),
                approved=0))

    # Keep a warning for all members of each unit or suspected photo family.
    # This prioritizes checks only. It does not change the previous eligibility rules.
    hold = {x['case'] for x in ledger if x['status'] not in supported or x['indirect']}
    while True:
        units = {x['unit'] for x in ledger if x['case'] in hold}
        families = {x['possible_family'] for x in ledger if x['case'] in hold and x['possible_family']}
        additional = {x['case'] for x in ledger if x['unit'] in units or x['possible_family'] in families}
        if additional <= hold:
            break
        hold.update(additional)
    for r in ledger:
        if r['status'] not in supported:
            reason = r['status']
        elif r['indirect']:
            reason = 'indirect similarity check'
        elif r['case'] in hold:
            reason = 'related view on hold'
        else:
            reason = 'first candidates'
        r['review_queue'] = reason
    first = [r for r in ledger if r['case'] not in hold]
    assert len(results)==97 and len({r['case'] for r in ledger})==102
    assert sum(x['review_boxes'] for x in results)==len(boxes)
    assert all(r['approved']==0 for r in ledger)
    assert not {r['unit'] for r in first} & units
    save('comparison.csv', results)
    save('box_checks.csv', boxes)
    save('candidate_status.csv', ledger)
    save('first_candidates.csv', first)
    save('review_flags.csv', [x for x in ledger if x['status'] not in supported])
    build_viewer(results,ledger,queue)
    summary = {'input_sha256':DIGESTS, 'new_reviews':len(results), 'review_boxes':len(boxes),
               'previous_confirmations':len(ledger)-len(results),'approved_additions':0,
               'prior_slots':len(previous),'conditional_slots':len(previous)+len(first),
               'baseline_lattice_vacancies':cfg['contrast_slots'],'blocked_runs':len(runs)}
    for source in queue:
        subset = [r for r in results if r['source']==source]
        candidates = [r for r in ledger if r['source']==source]
        subset_boxes = [b for b in boxes if b['source']==source]
        summary[source] = dict(reviews=len(subset), decisions=Counter(x['decision'] for x in subset),
            assisted=sum(x['assisted'] for x in subset), review_labels=Counter(b['label'] for b in subset_boxes),
            review_boxes=len(subset_boxes), reference_boxes=sum(x['reference_boxes'] for x in subset),
            match_count=sum(x['matched_geometry'] for x in subset),
            full_geometry=sum(x['full_geometry']==1 for x in subset),
            photos_with_reference=sum(bool(x['reference_boxes']) for x in subset),
            review_boxes_with_reference=sum(x['review_boxes'] for x in subset if x['reference_boxes']),
            edges=sum(x['touches_edge'] for x in subset_boxes), statuses=Counter(x['status'] for x in subset),
            queue=Counter(x['review_queue'] for x in candidates), indirect=sum(x['indirect'] for x in candidates),
            first_units=len({r['unit'] for r in first if r['source']==source}))
    (D/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
