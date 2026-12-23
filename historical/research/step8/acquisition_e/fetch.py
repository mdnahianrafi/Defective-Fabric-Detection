"""Download public research archives to isolated staging. No extraction or fitting."""
from pathlib import Path
import hashlib, zipfile, requests, concurrent.futures, json
D=Path(__file__).resolve().parent/'staging'
D.mkdir(exist_ok=True)
def fetch(name,url,size,expected):
    dest=D/name
    tmp=dest.with_suffix('.part')
    if not dest.exists():
        with requests.get(url,stream=True,timeout=(20,90)) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024*512):
                    f.write(chunk)
                    if f.tell()>size:
                        raise ValueError('unexpected size')
    p=dest if dest.exists() else tmp
    if p.stat().st_size!=size:
        raise ValueError((name,p.stat().st_size,size,p.open('rb').read(50)))
    with p.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    if name=='BDFD9_v3.zip' and digest!='fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539':
        raise ValueError('SHA mismatch')
    if expected:
        with p.open('rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest()!=expected:
                raise ValueError('publisher checksum mismatch')
    if name.endswith('.zip') and not zipfile.is_zipfile(p):
        raise ValueError('not zip')
    if p==tmp:
        p.rename(dest)
    print(name,digest,flush=True)
def job(name):
    if name=='BDFD9_v3.zip':
        import shutil,tempfile
        dest=D/name
        if dest.exists():
            with dest.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()=='fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539'
            return
        with tempfile.TemporaryDirectory(dir=D) as temp:
            pack=Path(temp)/'outer.zip'
            with requests.get('https://data.mendeley.com/public-api/zip/z49cc7zvfc/download/3',stream=True,timeout=(20,100)) as r:
                r.raise_for_status()
                with pack.open('wb') as f:
                    for chunk in r.iter_content(1048576):
                        f.write(chunk)
                        if f.tell()>800000000:
                            raise ValueError('unexpected download size')
            with zipfile.ZipFile(pack) as z:
                member,=z.infolist()
                if not member.filename.endswith('/'+name) or member.file_size!=770948880:
                    raise ValueError('unexpected archive')
                with z.open(member) as src,(D/'BDFD9_v3.part').open('wb') as out:
                    shutil.copyfileobj(src,out)
            tmp=D/'BDFD9_v3.part'
            with tmp.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!='fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539':
                    raise ValueError('checksum mismatch')
            tmp.rename(dest)
    else:
        fetch(name,'https://zenodo.org/api/records/19062236/files/'+name+'/content',*files[name])
files={'README.txt':(2500,'c90654b2c83cbcfddf7d71820c6f6891'),'Upload1.zip':(79292347,'328b705fb1d5b88484582dddba4a8ed9')}
def run(name):
    try:
        if name=='README.txt':
            meta=requests.get('https://zenodo.org/api/records/19062236',timeout=25).json()
            files[name]=next((x['size'],x['checksum'][4:]) for x in meta['files'] if x['key']==name)
        job(name)
    except Exception as exc:
        print(name,str(exc)[:120],flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    import sys
    list(pool.map(run,sys.argv[1:] or [*files,'BDFD9_v3.zip']))


