"""Build an offline review for the Step 8.14 queue, without reading test photos."""
import base64
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from PIL import Image

D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
sys.path.insert(0,str(S))
from prepare import annotations, CLASSES, digest, rows

def read(path):
    return json.loads(path.read_bytes())

def main():
    lock=R/'step7/evaluation_lock/manifest_v2.json'
    assert digest(lock)==read(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
    ref=read(lock)
    base=R.parent/ref['source_roots']['local_dataset']
    excluded=ref['fit_and_tuning_exclusions']
    queue=rows(S/'completeness_814/verification_queue.csv')
    cov={r['case']:r for r in rows(S/'completeness_814/coverage.csv')}
    options={r['case']:r for r in rows(S/'reconciliation_c/updated_options.csv')}
    members={r['path']:r for r in rows(R/'step5/islam_matches.csv')}
    assert len(queue)==38 and {r['case'] for r in queue}=={k for k,v in cov.items() if 'partial' in v.values()}
    labels=annotations()
    photos=[]
    random.Random(815).shuffle(queue)
    for row in queue:
        k=row['case']
        path=options[k]['path']
        sha=cov[k]['sha256']
        assert path not in excluded['local_paths'] and sha not in excluded['exact_image_sha256']
        assert options[k]['group'] not in excluded['groups']
        assert digest(base/path)==sha
        with Image.open(base/path) as im:
            w,h=im.size
            fmt=im.format.lower()
            assert fmt in ('jpeg','png') and im.getexif().get(274,1)==1
            im.load()
        if k=='C01':
            old=read(S/'reconciliation/evidence.json')['review']['1030']
            assert old['path']==path
            sets={'Original': [dict(type='visible_stain',xyxy=b[1:]) for b in old['human']]}
            for folder,file,key,title in [('recovery','step_8_6b_review.json','B13','Second'),
                    ('reconciliation_c','step_8_6c_review.json','C01','Latest')]:
                a,=[x for x in read(S/folder/file)['answers'] if x['id']==key]
                assert a['sha256']==sha
                sets[title]=[dict(type='visible_stain',xyxy=b['xyxy']) for b in a['boxes']]
            assert list(map(len,sets.values()))==[4,2,2]
        else:
            original=labels[members[path]['member']]
            assert len(original)==1 and CLASSES[original[0][0]].lower()==row['target']
            sets={'Source':[dict(type=row['target'],xyxy=original[0][1])]}
        for boxes in sets.values():
            for b in boxes:
                x,y,u,v=b['xyxy']
                assert 0<=x<u<=w and 0<=y<v<=h
        image=base64.b64encode((base/path).read_bytes()).decode()
        photos.append(dict(id=k,width=w,height=h,sha256=sha,sets=sets,src=f'data:image/{fmt};base64,{image}'))
    assert len({p['sha256'] for p in photos})==38
    manifest=[{k:v for k,v in p.items() if k!='src'} for p in photos]
    token=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    template=(D/'template.html').read_text(encoding='utf8')
    html=template.replace('__TOKEN__',token).replace('__PHOTOS__',json.dumps(photos,separators=(',',':')))
    (D/'REVIEW.html').write_text(html,encoding='utf8')
    print(len(photos),len(html),token[:12])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    main()
