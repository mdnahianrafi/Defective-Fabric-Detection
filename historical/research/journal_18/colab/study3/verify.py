"""Additional leakage screens and synthetic paired-report check."""
import sys, json, tempfile, hashlib
from pathlib import Path
from metrics import evaluate
from paired import paired
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parents[1]/'scene_check'))
from links import S,R,J,PHOTOS,read,inv,excluded,G,bad,nx
sys.path.insert(0,str(S))
from similarity import orientations
import zipfile
with zipfile.ZipFile(O/'inputs.zip') as z:
    m=json.loads(z.read('manifest.json'))
rows=m['items']
paths={x['sha256']:x['path'] for x in inv}
features={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text(encoding='utf-8-sig').splitlines())}
stress=[x for x in rows if x['split']=='stress']
active={paths[x['sha256']]:x['case'] for x in rows}
controls=read(S/'negatives_821l/liu_controls.csv')
protected=json.loads((R/'step7/evaluation_lock/manifest_v2.json').read_bytes())['items']
assert not {x['sha256'] for x in stress}&{x['sha256'] for x in controls+protected}
assert not {x['group'] for x in stress}&{x['group'] for x in inv if x['sha256'] in {r['sha256'] for r in controls+protected}}
for x in stress:
    p=paths[x['sha256']]
    vals=orientations(PHOTOS/p)
    assert features[p]==vals[0]
    for other,c in active.items():
        if other!=p:
            d=min((n^features[other]).bit_count() for n in vals)
            if d<=12:
                print('review',x['case'],c,d)
strong=nx.Graph((a,b) for a,b,e in G.edges(data=True) if e['weight']==0)
guard=set(bad)
for component in nx.connected_components(strong):
    if component&bad:
        guard.update(component)
print('hard links to guards',[r['case'] for r in rows if r['split']!='stress' and r['group'] in guard][:15])
pixels=read(R/'step2/provisional_groups.csv')
used={r['sha256'] for r in rows if r['split']!='stress'}
assert not {x['pixel_sha256'] for x in pixels if x['sha256'] in excluded}&{x['pixel_sha256'] for x in pixels if x['sha256'] in used}
eval_rows=[r for r in rows if r['split']!='train']
raw=json.dumps(evaluate(eval_rows,{r['case']:[] for r in eval_rows},m['classes'])).encode()
with tempfile.TemporaryDirectory(dir=O) as temp:
    root=Path(temp)
    for item in m['schedule']:
        d=root/item['run_id']
        d.mkdir()
        (d/'metrics.json').write_bytes(raw)
        (d/'complete.json').write_text(json.dumps(dict(inputs=root.name,run=d.name,hashes={'metrics.json':hashlib.sha256(raw).hexdigest()})))
    for model in {item['model'] for item in m['schedule']}:
        result=paired(root,model,m['schedule'])
        assert result['descriptive_at_025']['delta_far']['mean']==0 and len(result['paired'])==6
print('Synthetic paired summaries passed')
