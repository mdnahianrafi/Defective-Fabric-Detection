"""Score the fixed external sample. Run from github/ with paths to the archives, knit directory and local weights."""
import argparse,io,json,sys
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageOps
from select_external import verify,sha
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'demo'))
import app
out=ROOT/'evidence'/'external'

def run(key,arm,weights,readers):
    name,base,rel=app.MODELS[key]
    run_id=base.replace('baseline',arm)
    app.MODELS[key]=(name,run_id,rel)
    app.active=None
    app.WEIGHTS=weights
    path,digest=app.checkpoint(key)
    assert app.digest(path)==digest
    target=out/(run_id+'.jsonl')
    done=[json.loads(x) for x in target.read_text().splitlines()] if target.exists() else []
    selection=sum([json.loads((out/(t+'_selection.json')).read_text()) for t in ['local','knit']],[])
    assert [(x['run'],x['sha256'],x['checkpoint']) for x in done]==[(run_id,r[3],digest) for r in selection[:len(done)]]
    with target.open('a',encoding='utf8') as f:
        for i,(source,label,file,h) in enumerate(selection[len(done):],len(done)):
            raw=readers[source](file)
            assert sha(raw)==h
            with Image.open(io.BytesIO(raw)) as im:
                photo=ImageOps.exif_transpose(im).convert('RGB')
            boxes=app.inspect_image(photo,key,.001)
            print(json.dumps(dict(run=run_id,checkpoint=digest,sha256=h,detections=boxes),separators=(',',':')),file=f,flush=True)
            if i%20==0:print(run_id,i+1,flush=True)
    app.MODELS[key]=(name,base,rel)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['bdf','seams','knit','weights']:parser.add_argument(arg,type=Path)
    parser.add_argument('--arms',nargs='+',default=['diverse','baseline'],choices=['diverse','baseline'])
    args=parser.parse_args()
    verify(args.knit)
    with ZipFile(args.bdf) as b, ZipFile(args.seams) as s:
        readers={'BDFD9':b.read,'StitchingNet':s.read,'ISL-Knit':lambda n:(args.knit/n).read_bytes()}
        for arm in args.arms:
            for key in ['yolo','faster','rf']:run(key,arm,args.weights,readers)
