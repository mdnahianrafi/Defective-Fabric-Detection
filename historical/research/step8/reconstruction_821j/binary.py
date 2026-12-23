"""Any-defect development reconstruction. No changes to study releases or reserved roles."""
from reconcile import *
import math
if not __debug__:raise RuntimeError('Checks required')
# Validation and the benchmark quarantine are separate. No benchmark may score this broad candidate.
for x in g.read('../step5/pair_screen.csv'):
 if x['review_decision']=='uncertain' and x['path_a'] in by and x['path_b'] in by:
    join(by[x['path_a']]['group'],by[x['path_b']]['group'])
for x,ys in matches.items():
 for y in ys:join(x,y)
# Connect reviewed near-scene judgments and their known capture neighbors.
ids2={r['case']:r['group'] for r in g.read('recovery/candidates.csv')+g.read('feasibility_f/extra_groups.csv')}
ids2.update({r['id']:by[r['path']]['group'] for r in g.read('reconciliation/hole_screen.csv') if r['path'] in by})
serial=set()
for r in g.read('feasibility_f/capture_flags.csv'):
 if r['a'] in ids2 and r['b'] in ids2:serial.update([ids2[r['a']],ids2[r['b']]])
def closure(seeds):
 c=set(seeds);todo=list(c)
 while todo:
    new=edges[todo.pop()]-c;c.update(new);todo.extend(new)
 return c
no_fit=closure(reserve)
forbidden={r['pixel_hash'] for r in I if r['group'] in no_fit}
H={r['path']:r for r in pool}
for r in g.alloc:
 if r['case']=='Q11' or r['reason'].startswith('8.21C'):
    # Clean only for four targets is insufficient for the broader endpoint.
    if r['target']!='no visible target' or r['case'] in ('R1014','R1050'):
        H[r['path']]=dict(r,target='tear' if r['case']=='Q11' else r['target'])
opt={r['case']:r for r in g.read('reconciliation_c/updated_options.csv')}
for p in ('recovery/step_8_6b_review.json','reconciliation_c/step_8_6c_review.json'):
 for t in json.loads((g.S/p).read_bytes())['answers']:
    if t['id'] not in ('B06','B07','C03','C09','C12'):continue
    r=opt[t['id']]
    assert t['sha256']==by[r['path']]['sha256'] and t['decision']=='Visible defects'
    H[r['path']]=dict(r,target='visible_stain',xyxy=json.dumps([b['xyxy'] for b in t['boxes']]))
# Never substitute an archive label for a reviewed dispute or an explicit hold.
conflicts={r['group'] for r in g.read('reconciliation/review_actions.csv')}
conflicts.update(r['group'] for r in g.read('reconciliation/priority_decisions.csv'))
conflicts.update(r['group'] for r in g.read('scale_820/review_audit.csv'))
conflicts.update(r['group'] for r in g.read('reconciliation_c/review_key.csv'))
conflicts.update(r['group'] for r in g.read('recovery_d/triage.csv') if r['case']=='Sew3')
conflicts.update(r['group'] for r in g.alloc if r['role']=='hold')
conflicts.update(related)
conflicts.update(r['group'] for r in g.read('scale_820/review_audit.csv') if r['id']=='Q02')
for r in g.read('scale_820/review_audit.csv'):
 if r['id'] in {v['case'] for v in H.values()}:conflicts.update(r['withhold_groups'].split('|'))
conflicts.update(by[r['path']]['group'] for r in g.read('reconciliation/hole_screen.csv') if r['path'] in by and r['visual_screen'] in ['marker_or_arrow','uncertain_or_low_detail','button_or_attachment','seam_or_edge'])
conflicts.update(before[k]['group'] for k in alerts if k in before)
conflicts.update(before[k]['group'] for k in ['T198','T187'])
conflicts.update(r['group'] for r in g.read('history_821f/key.csv'))
conflicts.update(r['group'] for r in I if r['prior_hold'] and r['prior_hold']!='inactive definition')
for r in g.read('reconciliation_c/updated_options.csv'):
 if r['role']=='validation':no_fit.update(closure([r['group']]))
types=defaultdict(set)
for item in I:
 if item['source']=='Islam' and item['group'] not in g.blocked:
    types[item['group']].add(item['source_labels'])
def classify(r):
 k=r['group'];p=r['path']
 if k in g.blocked:return r['status']
 if k in val:return 'evaluation only'
 if k in pilot:return 'pilot validation'
 if k in no_fit or r['pixel_hash'] in forbidden:return 'group or exposure hold'
 if p in H:
    if H[p]['target']=='no visible target' and p.split('/')[1]!='defect_free' and not H[p]['case'].startswith('W'):return 'recheck broader absence'
    return 'reviewed'
 if k in known or k in conflicts:return 'prior decision or conflict'
 if r['source']=='Pathirana':return 'missing instance labels'
 if len(types[k])>1:return 'inconsistent archive group'
 if not json.loads(r['archive_boxes']):return 'no boxes'
 return 'archive'
def make():
 records=[];ledger=[]; seen=set()
 for i,r in enumerate(I,1):
    k=r['group'];p=r['path'];j=f'J{i:04d}'
    status=classify(r)
    t=H.get(p,{})
    direct_flag=any(sim[x]&reserve for x in graph[k])
    soft=bool(cache[k]&reserve) or direct_flag or k in serial
    identity=t.get('case',j)
    if status in ('reviewed','archive'):
        if status=='reviewed':
            boxes=json.loads(t['xyxy']);tag=t['target']
        else:
            raw=json.loads(r['archive_boxes']);tag=r['source_labels']
            boxes=[[max(0,x),max(0,y),min(int(r['width']),u),min(int(r['height']),v)] for _,x,y,u,v in raw]
            assert all(max(-x,-y,u-int(r['width']),v-int(r['height']))<.5 for _,x,y,u,v in raw)
        assert all(0<=x<u<=int(r['width']) and 0<=y<v<=int(r['height']) for x,y,u,v in boxes)
        assert boxes or status=='reviewed'
        assert k not in no_fit and r['sha256'] not in g.ex['exact_image_sha256'] and p not in g.ex['local_paths']
        assert r['pixel_hash'] not in seen
        seen.add(r['pixel_hash'])
        records.append(dict(case=identity,source=r['source'],path=p,sha256=r['sha256'],group=k,unit=min(closure([k])),width=r['width'],height=r['height'],target='defect' if boxes else 'background',xyxy=json.dumps(boxes),evidence=status,original_type=tag,archive_split=r['archive_split'],soft_hold=int(soft),role='train'))
    ledger.append(dict(id=j,case=identity,source=r['source'],path=p,sha256=r['sha256'],group=k,status=status,verification=r['verification'],archive_split=r['archive_split'],archive_types=r['source_labels'],explicit_aug=r['explicit_aug'],prior_hold=r['prior_hold'],serial_flag=int(k in serial),direct_flag=int(direct_flag),soft_hold=int(soft),bounds_flags=r['invalid']))
 assert len(ledger)==2926 and len(records)==len({t['case'] for t in records})
 save('any_defect_ledger.csv',ledger)
 save('full_train.csv',records)
 counts=[]
 for status in sorted({r['status'] for r in ledger}):
    c=Counter(t['source'] for t in ledger if t['status']==status)
    counts.append(dict(status=status,Islam=c['Islam'],Pathirana=c['Pathirana'],total=sum(c.values())))
 save('any_counts.csv',counts)
 for c in counts:print(*c.values())
 print('train',len(records),len({t['unit'] for t in records}),sum(len(json.loads(t['xyxy'])) for t in records),Counter(t['evidence'] for t in records),Counter(t['original_type'] for t in records))
 print('withheld',[(r['case'],r['target']) for r in pool if r['group'] in no_fit])
 print('held soft',Counter((r['evidence'],r['soft_hold']) for r in records))
 return records
if __name__=='__main__':make()
