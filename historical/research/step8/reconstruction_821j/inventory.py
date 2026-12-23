"""Step 8.21J: reconcile immutable input inventory without opening held benchmark photos."""
from explore import *
from pathlib import Path
import hashlib,io,json,zipfile,csv
from PIL import Image
from collections import defaultdict
D=Path(__file__).resolve().parent
def save(name,rows):
 with (D/name).open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
def check(r):
 p=r['path']
 src=g.base/p
 rec=files[p]
 assert src.stat().st_size==int(rec['bytes'])
 assert rec['sha256']==r['sha256']==pixels[p]['sha256']
 if r['group'] in g.blocked:return 'custody metadata'
 raw=src.read_bytes()
 assert hashlib.sha256(raw).hexdigest()==r['sha256']
 with Image.open(io.BytesIO(raw)) as im:
    im.load()
    assert im.size==(int(rec['width']),int(rec['height']))
 return 'decoded and hashed'
if __name__=='__main__':
 files={r['path']:r for r in g.read('../step1/image_inventory.csv')}
 pixels={r['path']:r for r in g.read('../step2/provisional_groups.csv')}
 assert len(I)==len({r['path'] for r in I})==2926
 assert {p for p,f in files.items() if f['folder'] in ('fabric_defect','stain','defect_free')}=={r['path'] for r in I}
 raw=g.S.parent/'step1/raw/islam'
 meta=json.loads((raw/'source_metadata.json').read_bytes())
 src=raw/meta['filename']
 assert g.digest(src)==meta['content_details']['sha256_hash']
 bymember={r['member']:r for r in g.read('../step5/islam_matches.csv')}
 boxes=defaultdict(list)
 archive={}
 with zipfile.ZipFile(src) as z:
    for split in ('train','valid','test'):
        d=json.loads(z.read(split+'/_annotations.coco.json'))
        cats={c['id']:c['name'] for c in d['categories']}
        images={}
        for im in d['images']:
            m=bymember[split+'/'+im['file_name']]
            p=m['path']
            assert files[p]['sha256']==m['sha256'] and p not in archive
            assert all(int(files[p][k])==im[k] for k in ['width','height'])
            images[im['id']]=p
            archive[p]=split
        for b in d['annotations']:
            p=images[b['image_id']]
            x,y,w,h=b['bbox']
            boxes[p].append([cats[b['category_id']],x,y,x+w,y+h])
 assert len(archive)==2468
 results=[]
 for r in I:
    p=r['path']
    w,h=int(files[p]['width']),int(files[p]['height'])
    protected=r['group'] in g.blocked
    assert (p in archive)==(r['source']=='Islam')
    b=boxes[p] if not protected else []
    if not protected:assert '|'.join(sorted({x[0] for x in b}))==r['source_labels']
    invalid=sum(not(0<=x<u<=w and 0<=y<v<=h) for _,x,y,u,v in b)
    results.append(dict(**r,width=w,height=h,pixel_hash=pixels[p]['pixel_sha256'],archive_split=archive.get(p,''),explicit_aug=int('augment' in p.lower()),verification=check(r),archive_boxes=json.dumps(b) if not protected else '',invalid=invalid if not protected else ''))
 save('inventory.csv',results)
 print(Counter(r['verification'] for r in results))
 print(Counter((r['source'],r['archive_split']) for r in results))
 print('unique bytes',len({r['sha256'] for r in results}),'pixels',len({r['pixel_hash'] for r in results}))
 print('bad',sum(r['invalid'] or 0 for r in results))
