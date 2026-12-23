import subprocess,sys
from pathlib import Path
for seed in ('20261215','20261216','20261217'):
    for arm in ('control','combined'):
        name=seed+'_'+arm
        if Path(name,'weights/last.pt').is_file() and Path(name,'success').exists():
            continue
        with open(name+'.log','xb') as log:
            subprocess.run([sys.executable,'-u','run.py','--fit',seed,arm],stdout=log,stderr=subprocess.STDOUT,check=True)
        Path(name,'success').touch()
        print(name,'finished',flush=True)
