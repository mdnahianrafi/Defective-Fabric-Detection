from screen import *
rows=list(csv.DictReader(open(D/'review.csv')))
boxes=list(csv.DictReader(open(D/'geometry.csv')))
assert len(boxes)==813
z=zipfile.ZipFile(M/'Fabric_Detection_821M.zip')
out=D/'photos'
out.mkdir(exist_ok=True)
for r in rows:
    name=r['case']+'.jpg'
    raw=z.read('pool/'+name)
    assert hashlib.sha256(raw).hexdigest()==r['sha256']
    (out/name).write_bytes(raw)
    r['regions']=[json.loads(b['xyxy']) for b in boxes if b['case']==r['case']]
    assert len(r['regions'])==int(r['boxes'])
(D/'Review.html').write_text((D/'template.html').read_text(encoding='utf-8-sig').replace('__DATA__',json.dumps(rows)),encoding='utf8')
