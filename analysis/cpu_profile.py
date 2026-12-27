"""Measure the local inspection pipeline on the 28 development photographs."""
import gc
import io
import json
import platform
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "demo"))
import app


def measure(archive, cpu):
    with zipfile.ZipFile(archive) as bundle:
        cases = [x for x in json.loads(bundle.read("manifest.json"))["items"] if x["split"] == "panel"]
        assert len(cases) == 28
        photos = [ImageOps.exif_transpose(Image.open(io.BytesIO(bundle.read(x["file"])))).convert("RGB") for x in cases]
    results = dict(cpu=cpu, system=platform.platform(), python=platform.python_version(),
                   cases=[x["case"] for x in cases], warmup=3, passes=2, cutoff=0.25, models={})
    for key in ("yolo", "faster", "rf"):
        app.active = None
        gc.collect()
        app.active = key, app.load_detector(key)
        count = app.active[1].parameter_count()
        print(key, count, flush=True)
        for photo in photos[:3]:
            app.inspect_image(photo, key, 0.25)
        times = []
        for photo in photos * 2:
            start = time.perf_counter_ns()
            app.inspect_image(photo, key, 0.25)
            times.append((time.perf_counter_ns() - start) / 1e6)
        median, p95 = np.percentile(times, [50, 95])
        results["models"][key] = dict(parameters=count, threads=torch.get_num_threads(),
                                     median_ms=median, p95_ms=p95, times_ms=times)
        print(key, median, p95, flush=True)
    results["versions"] = {k: version(k) for k in ("torch", "torchvision", "ultralytics", "rfdetr","numpy","Pillow")}
    (root / "results/cpu_profile.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    measure(sys.argv[1], sys.argv[2])
