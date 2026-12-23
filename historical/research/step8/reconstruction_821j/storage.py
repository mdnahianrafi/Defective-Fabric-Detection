"""Two independent full-state saves per run, newest verified commit wins."""
import hashlib,json,os,shutil
from pathlib import Path

def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
        return h.hexdigest()

def publish(src,dest):
    tmp=dest.with_suffix(dest.suffix+'.partial')
    shutil.copyfile(src,tmp)
    h=digest(src)
    if digest(tmp)!=h:raise IOError('Drive copy failed: '+str(dest))
    os.replace(tmp,dest)
    return h

def latest(folder,config):
    markers=sorted(folder.glob('epoch_*.json'),reverse=True)
    for marker in markers:
        try:
            info=json.loads(marker.read_text())
            if info['config']!=config:raise RuntimeError('Run settings changed. Use the original notebook or a new run ID.')
            if marker.stem!=f"epoch_{info['epoch']:04d}":raise ValueError()
            if all(digest(marker.with_suffix(ext))==info['hashes'][ext] for ext in ['.pt','.csv']):
                return info['epoch'],marker.with_suffix('.pt')
        except (OSError,KeyError,ValueError,TypeError):
            pass
        print('Ignoring incomplete checkpoint',marker.name)
    if markers:raise RuntimeError('No verified checkpoint. Check Drive sync before retrying.')
    return 0,None

def commit(folder,config,epoch,pt,csvfile):
    marker=folder/f'epoch_{epoch:04d}.json'
    hashes={e:publish(p,marker.with_suffix(e)) for e,p in [('.pt',pt),('.csv',csvfile)]}
    tmp=marker.with_suffix('.json.partial')
    tmp.write_text(json.dumps(dict(config=config,epoch=epoch,hashes=hashes),indent=2))
    os.replace(tmp,marker)
    if latest(folder,config)[0]!=epoch:raise IOError('Checkpoint readback failed')
    # Keep the current and preceding epoch. Never prune unrelated files.
    for m in folder.glob('epoch_*.json'):
        if m.stem[6:].isdigit() and int(m.stem[6:])<epoch-1:
            for ext in ['.json','.csv','.pt']:m.with_suffix(ext).unlink(missing_ok=True)
