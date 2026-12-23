from pathlib import Path
import hashlib,json,zipfile,csv
D=Path(__file__).resolve().parent
S=D.parent
strict=S/'recovery_821c/strict'
base=S.parent.parent/json.loads((S.parent/'step7/evaluation_lock/manifest_v2.json').read_bytes())['source_roots']['local_dataset']
def sha(b):return hashlib.sha256(b).hexdigest()
if not __debug__:raise RuntimeError('Enable assertions')
out=D/'Fabric_Detection_821J.zip'
sums={}
with zipfile.ZipFile(out,'w') as z:
 def put(n,b):
    assert n not in sums
    sums[n]=sha(b)
    z.writestr(zipfile.ZipInfo(n),b)
 for n in ['prepare.py','classes.json','plans.json','plan_counts.csv','README.md']:
    put(n,(D/n).read_bytes())
 adapter=(strict/'faster_data.py').read_bytes()
 assert sha(adapter)==json.loads((strict/'checksums.json').read_bytes())['faster_data.py']
 put('faster_data.py',adapter)
 for f in sorted(D.glob('fold_*_*.csv')):put(f.name,f.read_bytes())
 for role in ('train','held'):
    with (D/f'fold_full_{role}.csv').open() as f:
        for r in csv.DictReader(f):
            b=(base/r['path']).read_bytes()
            assert sha(b)==r['sha256']
            put('pool/'+r['case']+'.jpg',b)
 put('checksums.json',json.dumps(sums,indent=2).encode())
(D/'SHA256.txt').write_text(sha(out.read_bytes())+'  '+out.name+'\n')
print(out.stat().st_size)
