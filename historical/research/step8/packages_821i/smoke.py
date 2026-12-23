"""Local interruption smoke test on generated shapes. No study images."""
import sys,os,tempfile,shutil,json,zipfile,hashlib,csv,io
from pathlib import Path
from PIL import Image,ImageDraw
from storage import digest
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'combined_816'))
from train import torch
torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as temp:
    t=Path(temp)
    local=t/'fabric_821i'
    local.mkdir()
    shutil.copyfile(D.parent/'combined_816/yolo26n.pt',local/'yolo26n.pt')
    root=t/'drive/MyDrive/Fabric_821I'
    root.mkdir(parents=True)
    archive=root/'Fabric_CV_821I.zip'
    contents={'prepare.py':(D/'prepare.py').read_bytes().replace(b'142',b'4').replace(b'71',b'4'),'runs.json':json.dumps(json.loads((D/'runs.json').read_text())[:1]).encode()}
    for role in ['train','held']:
        stream=io.StringIO()
        w=csv.writer(stream)
        w.writerow('case role held_fold width height sha256 target xyxy'.split())
        for i in range(4):
            k=role+str(i)
            im=Image.new('RGB',(64,64),(i*30,50,20 if role=='held' else 10))
            ImageDraw.Draw(im).rectangle([8,10,40,50],fill='white')
            buf=io.BytesIO()
            im.save(buf,'JPEG')
            b=buf.getvalue()
            contents['pool/'+k+'.jpg']=b
            w.writerow([k,role,1 if role=='held' else 2,64,64,hashlib.sha256(b).hexdigest(),'hole','[[8,10,40,50]]'])
        contents['fold_1_'+role+'.csv']=stream.getvalue().encode()
    contents['checksums.json']=json.dumps({k:hashlib.sha256(b).hexdigest() for k,b in contents.items()}).encode()
    with zipfile.ZipFile(archive,'w') as z:
        for k,b in contents.items():z.writestr(k,b)
    script=(D/'colab_train.py').read_text().replace('/content/',t.as_posix()+'/').replace('torch.cuda.is_available()','True').replace('torch.cuda.get_device_name(0)',"'cpu'").replace('device=0',"device='cpu'").replace('epochs=100','epochs=3').replace('imgsz=640','imgsz=64').replace('==142','==4').replace("expected='14fa", "expected='14fa")
    script=script.replace((D/'SHA256.txt').read_text().split()[0],digest(archive))
    try:
        exec(script.replace('        print(tag,\'Drive verified epoch\'','        raise InterruptedError()\n        print(tag,\'Drive verified epoch\''),{})
    except InterruptedError:print('INTERRUPTED')
    else:raise AssertionError()
    os.chdir(D)
    shutil.rmtree(local)
    exec(script,{})
    exec(script,{})
    os.chdir(D)
    print('PASS restart and skip')