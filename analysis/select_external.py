"""Reproduce the external selection from archive metadata, optionally checking ISL bytes."""
from collections import Counter
import csv, hashlib, json, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
audit = ROOT / 'evidence'
out = audit / 'external'

def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def rank(name):return sha(('20261213/'+name).encode())
def cases(audit):
    for r in read(audit/'bdfd9_visual_screen.csv'):
        if r['visual_status']=='conservative positive shortlist':
            assert r['historical_exact_match']=='0'
            yield 'BDFD9',r['candidate_class'],'BDFD9_v3/'+r['source_split']+'/images/'+r['image'],r['sha256']
    rows=read(audit/'stitchingnet_seg_file_audit.csv')
    freq=Counter(r['sha256'] for r in rows)
    for code in ('0','1','2','4','10'):
        n=40 if code=='0' else 10
        pool=[r for r in rows if r['split']=='test' and r['label'].split('.')[0]==code and r['consistent']=='1' and r['history_exact_match']=='0' and freq[r['sha256']]==1 and int(r['nonempty_mask'])==int(code!='0')]
        assert len(pool)>=n,(code,len(pool))
        for r in sorted(pool,key=lambda x:rank(x['file_name']))[:n]:
            yield 'StitchingNet',r['label'],'dataset/'+r['file_name'],r['sha256']

def verify(knit_dir=None):
    local = json.loads((out / 'local_selection.json').read_text())
    assert local == [list(r) for r in cases(audit)]
    knit = json.loads((out / 'knit_selection.json').read_text())
    rows = read(audit / 'isl_knit_mirror_labels.csv')
    index = {r['path']: (int(r['bytes']), int(r['crc32'],16))
             for r in read(audit / 'isl_knit_mirror_index.csv') if '/images/' in r['path']}
    freq = Counter(index.values())
    selected = []
    for code, label, n in [('', 'empty', 20), ('3', 'oil spot', 10), ('4', 'hole', 10)]:
        pool = [r['image'] for r in rows if r['publisher_split']=='test'
                and r['class_ids']==code and r['label_present']=='1'
                and freq[index[r['image']]]==1]
        assert len(pool) >= n
        for name in sorted(pool, key=rank)[:n]:
            selected.append(['ISL-Knit', label, name])
    assert selected == [r[:3] for r in knit]
    if knit_dir:
        for _, _, name, digest in knit:
            raw = (knit_dir / name).read_bytes()
            assert (len(raw), zipfile.crc32(raw)) == index[name]
            assert sha(raw) == digest
    known = set((out / 'inventory_hashes.txt').read_text().splitlines())
    known.update(r['sha256'] for r in json.loads((ROOT / 'manifests/study3_manifest.json').read_bytes())['items'])
    hashes = {r[3] for r in local + knit}
    assert len(hashes) == len(local) + len(knit) == 164
    assert not hashes.intersection(known)
    print('Verified selection and exact-file separation for 164 external images.')

if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else None)
