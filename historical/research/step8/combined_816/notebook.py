"""Create an optional Colab reproduction notebook. Does not run training."""
import ast
import json
from pathlib import Path

D=Path(__file__).resolve().parent
cells=[]
def cell(text,code=True):
    entry={'cell_type':'code' if code else 'markdown','metadata':{},'source':text.splitlines(True)}
    if code:
        ast.parse(text)
        entry.update(outputs=[],execution_count=None)
    cells.append(entry)

cell("""# Step 8.16 · Optional reproduction
The local run is the study record. Running this notebook creates another development fit. Use a fresh T4 runtime, upload combined_816.zip when prompted, and save the result download before disconnecting. Device and library differences can change results. Keep reproductions separate.

The final epoch is the primary endpoint. The earliest peak is descriptive. The evaluation replays both on CPU to match the local analysis. No test data are included.""",False)
cell("""import sys, subprocess, hashlib, urllib.request
from pathlib import Path
from google.colab import files
import torch
assert torch.cuda.is_available(), 'Connect a T4 before uploading.'
root=Path('/content/combined_816')
root.mkdir(exist_ok=True)
assert not (root/'run/results.csv').exists(), 'Preserve the previous run and use a new runtime.'
archive=root/'combined_816.zip'
if not archive.exists():
    upload=files.upload()
    archive.write_bytes(upload['combined_816.zip'])
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='69e34a67fbb24de59e77d80cc6afb17879225ffb78a26c420114db4babec1063'
subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.4.236','polars'])
weights=root/'yolo26n.pt'
urllib.request.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt',weights)
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
print('Verified data and initial weights',torch.cuda.get_device_name(0))""")
for name in ('train.py','evaluate.py','viewer.py','viewer.in'):
    text=(D/name).read_text(encoding='utf8')
    if name.endswith('.py'):
        ast.parse(text)
    cell(f"(root/{name!r}).write_text({text!r},encoding='utf8')")
cell("""subprocess.check_call([sys.executable,'train.py'],cwd=root)
print((root/'run/environment.json').read_text())""")
cell("""import zipfile
subprocess.check_call([sys.executable,'evaluate.py'],cwd=root)
subprocess.check_call([sys.executable,'viewer.py'],cwd=root)
result=Path('/content/Step_8_16_reproduction.zip')
with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
    for sub in ('run','analysis'):
        for p in (root/sub).rglob('*'):
            if p.is_file():
                z.write(p,p.relative_to(root))
    z.write(root/'dataset/manifest.csv','manifest.csv')
with zipfile.ZipFile(result) as z:
    assert z.testzip() is None and 'run/weights/last.pt' in z.namelist()
print(hashlib.sha256(result.read_bytes()).hexdigest())
files.download(str(result))""")
doc=dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',
         kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
(D/'Reproduce_816.ipynb').write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
