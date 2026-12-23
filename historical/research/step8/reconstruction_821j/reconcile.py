from geometry import *
from collections import Counter
pairs=g.read('reconstruction_821j/pairs.csv')
assert len(pairs)>30000
matches=defaultdict(set)
for p in pairs:
 if int(p['inliers'])>=6:
    matches[p['group_a']].add(p['group_b'])
    matches[p['group_b']].add(p['group_a'])
slot={r['path']:j for j,r in options.items()}
existing={r['path']:r for r in pool}
old={r['path']:r for r in g.alloc}
before={r['case']:r for r in g.read('recovery/candidates.csv')}
alerts={r['case'] for r in g.read('feasibility_f/review_paths.csv')}
alerts.update(r['case'] for r in g.read('review_815/reviewed_coverage.csv') if r['disposition']=='hold')
alerts.update(['T172','T003'])
check={r['group'] for r in g.read('split_821/queue.csv') if r['status']!='unlabeled'}
cases={r['group']:r['case'] for r in g.alloc+g.candidates}
groups=defaultdict(list)
for j,r in options.items():groups[r['group']].append(j)
rep={k:min(js,key=lambda j:(options[j]['explicit_aug'],options[j]['archive_split']!='train',j)) for k,js in groups.items()}
related=set()
for r in g.read('scale_820/review_audit.csv'):
 if r['id'] in {t['case'] for t in pool}:related.update(r['withhold_groups'].split('|'))
def label(r):
 p,k=r['path'],r['group']
 if k in g.blocked:return r['status']
 if k in val:return 'development evaluation'
 if k in pilot:return 'pilot validation'
 if p in existing:
    if k in hard|direct:return 'prior pilot scene conflict'
    return 'reviewed train'
 if k in known and k not in train:return 'earlier hold or diagnostic'
 if k in hard:return 'scene or group hold'
 if k in direct:return 'direct similarity hold'
 if cache[k]&reserve:return 'indirect or historical link'
 if p not in slot:return 'other unresolved'
 if matches[k] & hard:return 'geometric conflict'
 if k in train:return 'variant of reviewed photo'
 if k in related or k in check or graph[k]&train or matches[k]&train or k in g.blocked:return 'related review'
 if r['source']=='Pathirana':
    return 'Pathirana needs boxes or absence check' if not r['prior_hold'] else 'earlier ambiguity'
 if not r['mapped_hints']:return 'no four-class source label'
 if cands.get(k) in alerts:return 'earlier hold or diagnostic'
 return 'Islam needs whole-photo check'
def main():
 ledger=[]
 for i,r in enumerate(I,1):
    k=r['group'];p=r['path'];j=f'J{i:04d}'
    status=label(r)
    assert status!='other unresolved'
    ledger.append(dict(id=j,source=r['source'],path=p,sha256=r['sha256'],group=k,archive_split=r['archive_split'],source_labels=r['source_labels'],prior_pilot=r['prior_pilot'],prior_hold=r['prior_hold'],prior_id=cases.get(k,cands.get(k,'')),baseline=int(p in existing),explicit_aug=r['explicit_aug'],verification=r['verification'],status=status,representative=int(rep.get(k)==j),pilot_scene_groups='|'.join(sorted(graph[k]&pilot)),geometry_flags='|'.join(sorted(matches[k]-{k}))))
 assert len(ledger)==len({r['sha256'] for r in ledger})==2926
 save('ledger.csv',ledger)
 counts=[]
 for status in dict.fromkeys(r['status'] for r in ledger):
    vals=Counter(r['source'] for r in ledger if r['status']==status)
    counts.append(dict(status=status,Islam=vals['Islam'],Pathirana=vals['Pathirana'],total=sum(vals.values())))
 save('counts.csv',counts)
 print(counts)
 print('review',[(r['id'],r['prior_id']) for r in ledger if r['status'].startswith('Islam needs') and r['representative']])
 print('sift',len(pairs),sum(int(p['inliers'])>=6 for p in pairs))
if __name__=='__main__':main()
