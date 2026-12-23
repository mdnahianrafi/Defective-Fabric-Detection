"""Optional post-fit check for the unchanged 8.21J run layout."""
from diagnostic import *
import argparse
def alarms_for(root,plan,fold):
    folder=root/f'yolo26n_f{fold}_s20261213'
    meta=load(folder/'epoch_0100.json')
    assert meta['epoch']==100 and meta['config']['run']['fold']==str(fold)
    assert meta['config']['data']==(J/'SHA256.txt').read_text().split()[0]
    values=load(folder/'predictions.json')
    assert set(values)=={t['case'] for t in plan if str(t['fold'])==str(fold)}
    assert all(isinstance(v,list) for v in values.values())
    assert all(0.25<=b['score']<=1 and len(b['xyxy'])==4 for v in values.values() for b in v)
    return {k:bool(v) for k,v in values.items()}
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='local copy of yolo_100_v1')
    parser.add_argument('mode',choices=['cv','full'])
    args=parser.parse_args()
    cv,full=run()
    rows=full if args.mode=='full' else cv
    alarms={}
    for fold in sorted(set(r['fold'] for r in rows)):
        batch=alarms_for(args.root,rows,fold)
        assert not alarms.keys() & batch.keys()
        alarms.update(batch)
    save(args.mode+'_model_comparison.csv',compare(rows,alarms))
