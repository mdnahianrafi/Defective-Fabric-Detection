"""Create a self-contained, blinded development-only scene review."""
from pathlib import Path
import base64,csv,json,hashlib,random
from PIL import Image

D=Path(__file__).resolve().parent
R=D.parents[1]
F=D.parent/'feasibility_f'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

sets=[
'T153 T169 T167 T151 T182 T183 H11 T152',
'T175 H60 H75 T171',
'T179 H49 T174',
'T181 H32',
'T188 T189 T192 T193 T195 T199 T202 T203 T212 H09 H53 T173 T176']
def main():
    lock=R/'step7/evaluation_lock/manifest_v2.json'
    assert sha(lock)==read(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
    meta=read(lock)
    e=meta['fit_and_tuning_exclusions']
    base=R.parent/meta['source_roots']['local_dataset']
    blocked=set(e['groups'])|{x['provisional_family'] for x in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv')}
    inventory={x['path']:x for x in rows(R/'step2/provisional_groups.csv')}
    reserved={inventory[p]['pixel_sha256'] for p in e['local_paths'] if p in inventory}
    reps={x['id']:x for x in rows(D.parent/'reconciliation/representatives.csv')}
    targets={x['case'] for x in rows(F/'review_paths.csv') if x['label'] in ('Hole','Sewing_error')}
    rng=random.Random(20261214)
    photos=[]
    key=[]
    for n,s in enumerate(sets,1):
        ids=s.split()
        rng.shuffle(ids)
        panel=[]
        for j,k in enumerate(ids,1):
            r=reps[k]
            p=r['path']
            f=base/p
            digest=sha(f)
            assert r['group'] not in blocked and p not in e['local_paths'] and digest not in e['exact_image_sha256']
            assert e['islam_capture_series'].lower() not in p.lower()
            assert digest==inventory[p]['sha256'] and inventory[p]['pixel_sha256'] not in reserved
            with Image.open(f) as im:
                im.load()
                assert im.size==(640,640) and im.format=='JPEG'
            item=dict(id=f'G{n}-{j:02}',sha256=digest)
            panel.append(dict(**item,src='data:image/jpeg;base64,'+base64.b64encode(f.read_bytes()).decode()))
            key.append(dict(**item,case=k,panel=n,target=k in targets,group=r['group'],path=p,authorized_for_fit='no'))
        photos.append(panel)
    assert len(targets)==14 and targets=={x['case'] for x in key if x['target']}
    assert len(key)==len({x['sha256'] for x in key})==30
    with (D/'key.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    html=(D/'review.html.in').read_text(encoding='utf8')
    (D/'REVIEW.html').write_text(html.replace('__DATA__',json.dumps(photos)),encoding='utf8')
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    main()
