"""Adapt the existing 50-epoch B recipe to a local CPU and preserve checkpoint recovery."""
import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
runtime=here/'cpu_runtime'
runtime.mkdir(exist_ok=True)
nb=json.loads((here/'Experiment_B.ipynb').read_bytes())
for node in ast.parse(''.join(nb['cells'][4]['source'])).body:
    call=node.value
    name=Path(ast.literal_eval(call.func.value.args[0])).name
    script=ast.literal_eval(call.args[0])
    if name=='colab_train.py':
        script=script.replace("assert __debug__ and torch.cuda.is_available(), 'Connect a GPU runtime, then rerun.'",
                              "assert __debug__\ntorch.set_num_threads(4)")
        script=script.replace('/content/drive/MyDrive/Fabric_Experiment_B',str(here).replace('\\','/'))
        script=script.replace('/content/fabric_experiment_b',str(runtime).replace('\\','/'))
        script=script.replace('device=0',"device='cpu'").replace('torch.cuda.get_device_name(0)',"'CPU'")
        script=script.replace("settings=dict(epochs=50","settings=dict(epochs=50")
        script=script.replace("config= dict(run=plan,", "config= dict(device='cpu',run=plan,")
        script=script.replace('Drive verified epoch','Verified local epoch')
        script=script.replace("    local=cache","    local=cache")
        script=script.replace("sys.path.insert(0,str(local))",'''sys.path.insert(0,str(local))
import csv
from ultralytics.engine.trainer import BaseTrainer

def read_results_csv_cpu(trainer):
    with trainer.csv.open(newline='') as stream:
        reader=csv.DictReader(stream)
        history={key:[] for key in reader.fieldnames}
        for row in reader:
            for key,value in row.items():
                history[key].append(int(value) if key=='epoch' else float(value))
    return history

BaseTrainer.read_results_csv=read_results_csv_cpu
import types
metrics_file=local/'metrics.py'
metrics_module=types.ModuleType("metrics")
exec(compile(metrics_file.read_text().replace("device=0","device='cpu'"),str(metrics_file),"exec"),metrics_module.__dict__)
sys.modules["metrics"]=metrics_module''')
    compile(script,name,'exec')
    (runtime/name).write_text(script)
# The training helper extracts into dataset and calls it its local root.
dataset=runtime/'dataset'
if not dataset.exists():
    dataset.mkdir()
    (dataset/'.our_cache').touch()
# Seed original pretrained weights after extraction and before launching the model.
script_path=runtime/'colab_train.py'
script=script_path.read_text().replace("weights=local/'yolo26n.pt'",
    "weights=Path("+repr(str(here.parent/'combined_816/yolo26n.pt'))+")")
compile(script,'colab_train.py','exec')
script_path.write_text(script)
env=os.environ.copy()
env['PYTHONPATH']=str(here.parent/'results_821n/.runtime')
env['YOLO_CONFIG_DIR']=str(here)
env['YOLO_AUTOINSTALL']='false'
env['OMP_NUM_THREADS']='4'
subprocess.run([sys.executable,'-u',str(script_path),'full'],cwd=runtime,env=env,check=True)
