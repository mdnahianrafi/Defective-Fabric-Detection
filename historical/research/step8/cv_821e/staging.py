from feasibility import *
staging=S/'acquisition_e/staging'
known={r['sha256'] for r in read('scale_820/inventory.csv')}
for name,h in [('Upload1.zip','cd3e83d9dd68f0f8c70ac0b870eb0f82e72a7343ef5a017601e1ea5c6719ea40'),('BDFD9_v3.zip','fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539')]:
 p=staging/name
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
 with zipfile.ZipFile(p) as z:
    if name=='Upload1.zip':
        unique={}
        for n in z.namelist():
            if n.lower().endswith(('.jpg','.png','.jpeg')):
                unique.setdefault(sha(z.read(n)),n)
        assert not known.intersection(unique)
        save('staged_stitch.csv',[dict(path=n,sha256=k,status='unverified, no boxes') for k,n in unique.items()])
        print('stitch',len(unique))
        continue
    m=list(csv.DictReader(z.read('BDFD9_v3/dataset_metadata.csv').decode().splitlines()))
    groups=collections.defaultdict(set)
    candidates=[]
    for r in m:
        groups[r['group_id']].add(r['split'])
        prefix='BDFD9_v3/'+r['split']
        boxes=[l for l in z.read(prefix+'/labels/'+Path(r['filename']).stem+'.txt').decode().splitlines() if l.split()[0]=='1']
        if not boxes:continue
        path=prefix+'/images/'+r['filename']
        digest=sha(z.read(path))
        assert digest not in known
        candidates.append(dict(path=path,sha256=digest,group=r['group_id'],split=r['split'],factory=r['factory_id'],boxes=len(boxes),status='unverified external'))
    assert all(len(groups[r['group']])==1 for r in candidates)
    save('staged_holes.csv',candidates)
    print('hole',collections.Counter((r['factory'],r['split']) for r in candidates))
