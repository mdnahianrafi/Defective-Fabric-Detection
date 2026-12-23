from pathlib import Path
import tempfile
from storage import latest,commit
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    f=p/'run'
    f.mkdir()
    for i in range(1,5):
        (p/'last.pt').write_bytes(bytes([i]))
        (p/'results.csv').write_text(str(i))
        commit(f,{},i,p/'last.pt',p/'results.csv')
    assert len(list(f.glob('*.pt')))==2
    (f/'epoch_0004.pt').write_bytes(b'corrupted')
    assert latest(f,{})[0]==3
    try:latest(f,{'changed':True})
    except RuntimeError:pass
    else:raise AssertionError()
    print('PASS rotation, fallback and configuration mismatch')
