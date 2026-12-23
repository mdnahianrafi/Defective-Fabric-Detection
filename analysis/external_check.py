import io,sys,json
from select_external import sha, verify
from pathlib import Path
from zipfile import ZipFile
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'demo'))
import app
out=ROOT/'evidence'/'external'
out.mkdir(exist_ok=True)
def run(records,reader,tag):
    records=list(map(tuple, records))
    known={r['sha256'] for r in json.loads((ROOT/'manifests/study3_manifest.json').read_bytes())['items']}
    assert len(records)==len(set(r[3] for r in records)) and not known.intersection(r[3] for r in records)
    for key in app.MODELS:
        path=out/f'{tag}_{key}.jsonl'
        done=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        assert [(r['source'],r['label'],r['name'],r['sha256']) for r in done]==records[:len(done)]
        with path.open('a',encoding='utf8') as f:
            for i,(source,label,name,digest) in enumerate(records[len(done):],len(done)):
                raw=reader(source,name)
                assert sha(raw)==digest
                with Image.open(io.BytesIO(raw)) as im: photo=ImageOps.exif_transpose(im).convert('RGB')
                det=app.inspect_image(photo,key,.25)
                print(json.dumps(dict(source=source,label=label,name=name,sha256=digest,run=app.MODELS[key][1],detections=det)),file=f,flush=True)
                if i%20==0: print(key,i+1,len(records),flush=True)
if __name__=='__main__':
    audit=Path(sys.argv[1])
    verify(audit if len(sys.argv)==2 else None)
    if len(sys.argv)==3:
        z={'BDFD9':ZipFile(sys.argv[2]),'StitchingNet':ZipFile(audit/'public_staging/StitchingNet-Seg.zip')}
        run(json.loads((out/"local_selection.json").read_text()),lambda s,n:z[s].read(n),'local')
    else:
        run(json.loads((out/'knit_selection.json').read_text()),lambda s,n:(audit/n).read_bytes(),'knit')
