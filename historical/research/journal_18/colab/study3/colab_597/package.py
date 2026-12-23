"""Package the confirmed 597-file draft from the previous verified archive."""
import csv, hashlib, json, zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
previous = here.parent
journal = previous.parents[1]
sha = lambda raw: hashlib.sha256(raw).hexdigest()

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

rosters = {arm: {r['case']: r for r in rows(previous/'warnings'/f'{arm}_revisit_draft.csv')}
           for arm in ('baseline', 'diverse')}
baseline, diverse = (set(r) for r in rosters.values())
assert len(baseline) == len(diverse) == 597
assert len(baseline & diverse) == 582
assert len({(r['model'],r['seed'],r['arm']) for r in rows(journal/'runs.csv')}) == 18
assert all(r['status']=='BLOCKED' for r in rows(journal/'runs.csv'))
dispute = {r['sha256'] for r in rows(journal/'dispute_hold.csv')}
assert len(dispute)==152
lock = journal.parent/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock.read_bytes())==lock.with_suffix('.sha256').read_text().split()[0]
guards = dispute | {r['sha256'] for r in json.loads(lock.read_bytes())['items']}
guards |= {r['sha256'] for r in rows(journal.parent/'step8/negatives_821l/liu_controls.csv')}
target=here/'inputs.zip'
temp=target.with_suffix('.tmp')
with zipfile.ZipFile(previous/'inputs.zip') as before, zipfile.ZipFile(temp,'w') as out:
    manifest=json.loads(before.read('manifest.json'))
    assert not manifest['released']
    kept=[r for r in manifest['items'] if r['split']!='train' or r['case'] in baseline|diverse]
    by_case={r['case']:r for r in kept}
    assert len(by_case)==692
    for arm,selected in rosters.items():
        assert {r['case'] for r in kept if r['split']=='train' and r['role'] in ('shared',arm+'_only')}==set(selected)
        assert len({r['group'] for r in selected.values()})==351
        assert sum(r['target']=='background' for r in selected.values())==73
        assert sum(len(json.loads(r['boxes'])) for r in selected.values())==745
        for case,row in selected.items():
            item=by_case[case]
            assert all(item[k]==row[k] for k in ('sha256','group','component','role','target','file'))
            assert item['boxes']==json.loads(row['boxes'])
    assert not {r['sha256'] for r in kept}&guards
    splits={}
    for r in kept:
        assert splits.setdefault(r['component'],r['split'])==r['split']
        content=before.read(r['file'])
        assert sha(content)==r['sha256']
        out.writestr(r['file'],content)
    manifest.update(items=kept, training_count=597, validation_count=30, stage='development_597')
    out.writestr('manifest.json',json.dumps(manifest))
temp.replace(target)
print('Packaged 612 unique training photos and 80 evaluation or validation photos.')
