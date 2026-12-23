from diagnostic import *
from compare_run import alarms_for
import tempfile
assert sha(R/'step7/evaluation_lock/manifest_v2.json')==load(R/'methodology/multiclass_v1/protocol.json')['reference_sha256']
assert len(read(D/'liu.csv'))==2896
assert len(read(D/'aitex.csv'))==246
assert sum(int(r['balanced_pairs']) for r in read(D/'fabric.csv'))==31
assert sum(int(r['foreground_tiles']) for r in read(D/'aitex.csv'))==69
assert len(read(D/'crop_screen.csv'))==301
assert len({r['unit'] for r in read(D/'crop_screen.csv')})==98
s=read(D/'source_rules.csv')
assert abs(float(s[1]['accuracy'])-5860/5928)<1e-6
assert float(s[1]['balanced_accuracy'])==float(s[1]['accuracy'])
assert len(train)==1114 and len(held)==39
assert len(read(D/'metadata_predictions.csv'))==244
with tempfile.TemporaryDirectory() as t:
    root=Path(t)
    f=root/'yolo26n_ffull_s20261213'
    f.mkdir()
    (f/'epoch_0100.json').write_text(json.dumps(dict(epoch=100,config=dict(run=dict(fold='full'),data=(J/'SHA256.txt').read_text().split()[0]))))
    (f/'predictions.json').write_text(json.dumps({'A':[dict(score=.8,xyxy=[0,0,2,2])],'B':[]}))
    test=[dict(case='A',source='fixture',fold='full',target='hole',dimension_alarm=True),dict(case='B',source='fixture',fold='full',target='background',dimension_alarm=True)]
    values=alarms_for(root,test,'full')
    assert compare(test,values)[-1]['balanced_accuracy']==1.0
    assert compare(test,values)[0]['specificity']==0.0
    assert compare(test[:1])[0]['specificity'] is None
print('PASS counts, label-only baselines, synthetic alarm comparison, reference digest')
