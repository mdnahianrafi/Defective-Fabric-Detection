"""Build an isolated release using the checked earlier adapters and notebook."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

D = Path(__file__).resolve().parent
J = D.parent / 'reconstruction_821j'
L = D.parent / 'negatives_821l'
strict = D.parent / 'recovery_821c/strict'
base = D.parents[2] / json.loads((D.parents[1] / 'step7/evaluation_lock/manifest_v2.json').read_bytes())['source_roots']['local_dataset']


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build():
    sums = {}
    out = D / 'Fabric_Detection_821M.zip'
    with zipfile.ZipFile(out, 'w') as z:
        def put(name, raw):
            assert name not in sums
            sums[name] = sha(raw)
            z.writestr(zipfile.ZipInfo(name), raw)
        for name in ('prepare.py', 'metrics.py'):
            put(name, (J / name).read_bytes())
        panels = (L / 'within_source.py').read_text(encoding='utf8')
        panels = panels.replace("J = Path(__file__).resolve().parent.parent / 'reconstruction_821j'",
                                "J = Path(__file__).resolve().parent")
        put('within_source.py', panels.encode('utf8'))
        adapter = (strict / 'faster_data.py').read_bytes()
        assert sha(adapter) == json.loads((strict / 'checksums.json').read_bytes())['faster_data.py']
        put('faster_data.py', adapter)
        for name in ('classes.json', 'plans.json', 'plan_counts.csv', 'source_counts.csv', 'archive_flags.csv', 'README.md'):
            put(name, (D / name).read_bytes())
        for f in sorted(D.glob('fold_*_*.csv')):
            put(f.name, f.read_bytes())
        for role in ('train', 'held'):
            with (D / f'fold_full_{role}.csv').open() as f:
                for r in csv.DictReader(f):
                    raw = (base / r['path']).read_bytes()
                    assert sha(raw) == r['sha256']
                    put('pool/' + r['case'] + '.jpg', raw)
        put('checksums.json', json.dumps(sums, indent=2).encode())
    with out.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    (D / 'SHA256.txt').write_text(digest + '  ' + out.name + '\n')
    return digest


def notebook(digest):
    old = (J / 'SHA256.txt').read_text().split()[0]
    nb = json.loads((J / 'YOLO26n_Detection_Resume.ipynb').read_bytes())
    code = (J / 'colab_train.py').read_text(encoding='utf8')
    assert old in code and "from metrics import evaluate,score,csv" in code
    code = code.replace(old, digest).replace('821J', '821M').replace('821j', '821m')
    code = code.replace('combined={}', 'combined={}\nby_fold={}\nfold_rows={}')
    code = code.replace('    combined.update(predictions)', '    combined.update(predictions)\n    by_fold[fold]=predictions')
    code = code.replace('all_rows.extend(csv.DictReader(f))', 'fold_rows[fold]=list(csv.DictReader(f))\n    all_rows.extend(fold_rows[fold])')
    start = code.index("report['by_source']={}")
    end = code.index("out=root/", start)
    code = code[:start] + "from within_source import evaluate as panels\nreport['by_source']=panels(fold_rows,by_fold,names)\n" + code[end:]
    assert 'by_fold[fold]=predictions' in code and 'all_rows.extend(fold_rows[fold])' in code
    compile(code, 'colab_train.py', 'exec')
    (D / 'colab_train.py').write_text(code, encoding='utf8')
    for i, cell in enumerate(nb['cells']):
        src = ''.join(cell['source']).replace('821J', '821M').replace('1,114', '1,111')
        if i == 0:
            src = src.replace('\n\nUpload', '\n\n**Exploratory only.** 651 archive photos belong to types with unresolved label disagreements. Review the 8.21M report before running. Do not reuse older checkpoints.\n\nUpload')
        if i == 4:
            src = '\n'.join(f'Path("/content/{name}").write_text({text!r})'
                            for name, text in [('storage.py', (J/'storage.py').read_text()), ('colab_train.py', code)])
        if cell['cell_type'] == 'code':
            compile(src, 'cell', 'exec')
        cell['source'] = src.splitlines(True)
    raw = json.dumps(nb, indent=1)
    assert digest in raw and old not in raw and '821J' not in raw and '821j' not in raw
    (D / 'YOLO26n_821M_Resume.ipynb').write_text(raw)
    # Use the existing comprehensive YOLO / torchvision / COCO cross-check on this archive.
    test = (J / 'validate.py').read_text(encoding='utf8').replace('821J.zip', '821M.zip')
    test = test.replace('    from prepare import prepare', '''    from prepare import prepare
    from metrics import evaluate,score,csv
    import within_source
    assert Path(within_source.__file__).parent == root
    within_source.self_test()''')
    (D / 'validate.py').write_text(test, encoding='utf8')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    notebook(build())
