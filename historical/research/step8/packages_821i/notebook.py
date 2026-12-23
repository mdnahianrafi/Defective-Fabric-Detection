import json
from pathlib import Path
D=Path(__file__).resolve().parent
cells=[]
def add(kind,text):
    if kind=='code':compile(text,'cell','exec')
    cells.append(dict(cell_type=kind,metadata={},source=text.splitlines(True),**(dict(outputs=[],execution_count=None) if kind=='code' else {})))
add('markdown','''# Fabric defect detection · YOLO26n · Three development folds

Upload Fabric_CV_821I.zip once to My Drive/Fabric_821I. Use a GPU runtime and run all cells. Approve Drive access. Use one active session only. If interrupted, reconnect to a GPU and run all cells again using the same account. Leave the Drive folder and notebook settings unchanged.

The last two verified epoch checkpoints and metrics are retained for each fold. A partly completed epoch can repeat. After an outage, wait for Drive to sync before restarting. Check for a previous checkpoint if a run unexpectedly announces a new start. The data and checkpoints must be your own trusted copies.

This notebook uses 100 epochs per fold, seed 20261213, batch 4 and 640 px. The required validation path points to training data. Ignore its metrics. Terminal weights are saved before optimizer stripping. Held photos are reserved for a separate evaluation. No other architectures are launched.''')
add('code','''from google.colab import drive
from pathlib import Path
import torch
assert torch.cuda.is_available(), "Select a GPU runtime and rerun."
print(torch.cuda.get_device_name(0))
drive.mount('/content/drive')
folder=Path('/content/drive/MyDrive/Fabric_821I')
folder.mkdir(parents=True, exist_ok=True)
assert (folder/'Fabric_CV_821I.zip').is_file(), "Upload Fabric_CV_821I.zip to My Drive/Fabric_821I then rerun."
for path in sorted(folder.glob('yolo_100_v1/*/epoch_*.json')):
    print('Saved marker',path.parent.name,path.name)''')
add('code','''import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.236'],check=True)''')
add('markdown','## Save the recovery code locally\nThis recreates both scripts after any runtime reset. The next cell starts or resumes training.')
add('code','\n'.join('Path("/content/'+n+'").write_text('+repr((D/n).read_text())+')' for n in ['storage.py','colab_train.py']))
add('markdown','## Train or resume\nLook for Drive verified epoch messages. Do not launch a second notebook on the same Drive run.')
add('code',"""subprocess.run([sys.executable,'-u','/content/colab_train.py'],cwd='/content',check=True)""")
add('code',"""for run in sorted((folder/'yolo_100_v1').glob('yolo26n_f*')):
    print(run.name, 'terminal saved' if (run/'epoch_0100.json').exists() else 'incomplete')""")
nb=dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
(D/'YOLO26n_Resume.ipynb').write_text(json.dumps(nb,indent=1))
