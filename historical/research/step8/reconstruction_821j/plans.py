"""Generate full development and supplementary cross-validation plans."""
from binary import *
classes=['broken_button','hole','sewing_error','visible_stain','button_hike','color_defect','foreign_yarn','tear']
(D/'classes.json').write_text(json.dumps(classes))
a=g.read('reconstruction_821j/full_train.csv')
def typed(t):
 r=by[t['path']]
 name=t.get('original_type',t['target']).lower()
 boxes=json.loads(t['xyxy'])
 if boxes:assert name in classes
 else:name='background'
 return dict(case=t['case'],source=t['source'],path=t['path'],sha256=r['sha256'],group=r['group'],unit=min(closure([r['group']])),width=r['width'],height=r['height'],target=name,xyxy=t['xyxy'],evidence=t.get('evidence','reviewed'),soft_hold=t.get('soft_hold','0'),archive_split=r['archive_split'])
full=[typed(r) for r in a]
evaluation=[typed(r) for r in g.alloc if r['role']=='valid']
assert len(evaluation)==39 and all(r['group'] not in no_fit for r in full)
assert all(not cache[r['group']]&val for r in full)
for r in full+evaluation:join(r['group'],min(cache[r['group']]))
components={}
for r in full+evaluation:
 k=r['group']
 if k not in components:
    c=closure([k])
    components.update(dict.fromkeys(c,min(c)))
 r['component']=components[k]
assert not {r['component'] for r in full}&{r['component'] for r in evaluation}
anchors={}
for r in full:
 if r['path'] in existing:
    i=existing[r['path']]['held_fold']
    assert anchors.setdefault(r['component'],i)==i
plans={}
seen=[]
summary=[]
for i in ['full','1','2','3']:
 train=full if i=='full' else [r for r in full if anchors.get(r['component'])!=i]
 held=evaluation if i=='full' else [r for r in full if r['path'] in existing and existing[r['path']]['held_fold']==i]
 for k in ['group','unit','component','case','sha256']:
    assert not {r[k] for r in train}&{r[k] for r in held}
 assert all(r['evidence']=='reviewed' for r in held)
 if i!='full':seen.extend(t['case'] for t in held)
 plans[i]={}
 for role,data in [('train',train),('held',held)]:
    save(f'fold_{i}_{role}.csv',[dict(r,role=role) for r in data])
    counts=Counter(t['target'] for t in data)
    summary.append(dict(plan=i,role=role,photos=len(data),boxes=sum(len(json.loads(t['xyxy'])) for t in data),units=len({r['unit'] for r in data}),**{k:counts[k] for k in classes+['background']}))
    plans[i][role]=len(data)
assert len(seen)==len(set(seen))==205
save('plan_counts.csv',summary)
(D/'plans.json').write_text(json.dumps(plans))
print((D/'plan_counts.csv').read_text())
