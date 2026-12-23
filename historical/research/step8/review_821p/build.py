"""Prepare anonymous photos and summarize the original run without changing it."""
import base64, csv, hashlib, io, json, statistics, zipfile
from pathlib import Path
from PIL import Image

here = Path(__file__).resolve().parent
run = here.parent / 'results_821n/Experiment_A_50_epochs_results.zip'
data = here.parent / 'reconciliation_821m/Fabric_Detection_821M.zip'
with zipfile.ZipFile(run) as z:
    marker = json.loads(z.read('epoch_0050.json'))
    raw = z.read('epoch_0050.csv')
    assert hashlib.sha256(raw).hexdigest() == marker['hashes']['.csv']
    rows = list(csv.DictReader(raw.decode().splitlines()))
assert [int(r['epoch']) for r in rows] == list(range(1,51))
keys = ['train/box_loss','train/cls_loss','train/l1_loss']
with (here/'losses.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['epochs',*keys])
    for i in range(0,50,5):
        writer.writerow([f'{i+1} to {i+5}',*[round(statistics.mean(float(r[k]) for r in rows[i:i+5]),7) for k in keys]])
with data.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest() == marker['config']['data']
photos = []
with zipfile.ZipFile(data) as z, (here/'key.csv').open('w',newline='') as f:
    order = sorted(csv.DictReader(io.StringIO(z.read('fold_full_held.csv').decode())),
                   key=lambda r: hashlib.sha256(('821P|20261213|'+r['case']).encode()).digest())
    writer = csv.writer(f)
    writer.writerow(['id','case','sha256'])
    for i,r in enumerate(order,1):
        raw = z.read('pool/'+r['case']+'.jpg')
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        with Image.open(io.BytesIO(raw)) as im:
            assert im.size==(int(r['width']),int(r['height']))
        alias = f'R{i:02}'
        writer.writerow([alias,r['case'],r['sha256']])
        photos.append(dict(id=alias,w=int(r['width']),h=int(r['height']),src=base64.b64encode(raw).decode()))
assert len(photos)==39
html = (here/'template.html').read_text(encoding='utf-8-sig')
(here/'Review.html').write_text(html.replace('__PHOTOS__',json.dumps(photos)),encoding='utf8')
