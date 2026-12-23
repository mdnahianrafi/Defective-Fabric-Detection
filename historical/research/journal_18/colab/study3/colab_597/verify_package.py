import hashlib
import json
import tempfile
import zipfile
from pathlib import Path
from dataset import prepare
from smoke_test import subset

here=Path(__file__).resolve().parent
with zipfile.ZipFile(here/'inputs.zip') as archive, tempfile.TemporaryDirectory(dir=here) as temp:
    root=Path(temp)
    archive.extractall(root)
    m=json.loads((root/'manifest.json').read_text())
    for arm in ('baseline','diverse'):
        assert len(subset(m['items'],arm,m['classes']))==14
        dest,scoring,names=prepare(root,arm)
        for split,count,boxes,clean in [('train',597,745,73),('valid',30,32,10)]:
            folder=dest/'images'/split
            data=json.loads((folder/'_annotations.coco.json').read_text())
            labels=list((dest/'labels'/split).glob('*.txt'))
            assert len(list(folder.glob('*.png')))==len(data['images'])==len(labels)==count
            assert len(data['annotations'])==sum(len(p.read_text().splitlines()) for p in labels)==boxes
            assert sum(not p.stat().st_size for p in labels)==clean
        assert len(scoring)==80 and len(names)==8
        print(f'{arm} conversion and smoke subset verified',flush=True)
for line in (here/'SHA256SUMS.txt').read_text().splitlines():
    digest,name=line.split('  ')
    with (here/name).open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
print('Archive and notebook digests verified.')
