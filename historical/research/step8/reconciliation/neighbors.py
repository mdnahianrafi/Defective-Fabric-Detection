"""Broad development triage. A filename alone cannot establish scene identity."""
from datetime import datetime
from itertools import product
from pathlib import Path
import re
from evidence import HERE, rows, write


def key(path):
    name=Path(path).name.split('.rf.')[0].replace('20240d508','20240508')
    stamp=re.search(r'(2024\d{4})_(\d{6})(?!\d)',name)
    if stamp:
        try:
            return ('time',datetime.strptime(stamp.group(0),'%Y%m%d_%H%M%S'))
        except ValueError:
            return None
    serial=re.match(r'IMG_(\d{4})_',name)
    return ('serial',int(serial[1])) if serial else None


def main():
    reps={r['id']:r for r in rows(HERE/'representatives.csv')}
    results=[]
    for a,b in product([k for k in reps if k.startswith('V')],[k for k in reps if k.startswith('T')]):
        x,y=key(reps[a]['path']),key(reps[b]['path'])
        if x and y and x[0]==y[0]:
            diff=abs(x[1]-y[1])
            if x[0]=='time':
                diff=int(diff.total_seconds())
            if diff<=(30 if x[0]=='time' else 2):
                results.append(dict(val=a,train=b,kind=x[0],gap=diff))
    write('near_names.csv',results)
    for v in sorted({r['val'] for r in results}):
        print(v,' '.join(r['train'] for r in results if r['val']==v))


if __name__=='__main__':
    main()
