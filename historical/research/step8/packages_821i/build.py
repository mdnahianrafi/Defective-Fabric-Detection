import csv,json,hashlib,zipfile,subprocess,sys
from pathlib import Path
D=Path(__file__).resolve().parent
H=D.parent/'cv_821h'
strict=D.parent/'recovery_821c/strict'
subprocess.run([sys.executable,str(H/'verify.py')],check=True)
def sha(b):return hashlib.sha256(b).hexdigest()
assert __debug__
base=D.parents[2]/json.loads((D.parents[1]/'step7/evaluation_lock/manifest_v2.json').read_bytes())['source_roots']['local_dataset']
with (H/'folds_3.csv').open() as f:pool=list(csv.DictReader(f))
out=D/'Fabric_CV_821I.zip'
checks={}
with zipfile.ZipFile(out,'w') as z:
    def put(n,b):
        assert n not in checks
        z.writestr(zipfile.ZipInfo(n),b)
        checks[n]=sha(b)
    for n,h in json.loads((H/'checksums.json').read_bytes()).items():
        b=(H/n).read_bytes()
        assert sha(b)==h
        put(n,b)
    for n in ['prepare.py','README.md','runs.json']:put(n,(D/n).read_bytes())
    adapter=(strict/'faster_data.py').read_bytes()
    assert sha(adapter)==json.loads((strict/'checksums.json').read_bytes())['faster_data.py']
    put('faster_data.py',adapter)
    for r in pool:
        b=(base/r['path']).read_bytes()
        assert sha(b)==r['sha256']
        put('pool/'+r['case']+'.jpg',b)
    put('checksums.json',json.dumps(checks,indent=2).encode())
(D/'SHA256.txt').write_text(sha(out.read_bytes())+'  '+out.name+'\n')
print(out.stat().st_size)
