# Local fabric inspection demo

Run the page from the root of the extracted GitHub package with Python 3.11 or newer.

    python -m pip install -r demo/requirements.txt
    python demo/app.py --prepare-weights "path/to/study3-export-001.zip"
    python demo/app.py

Open http://127.0.0.1:8765. On Windows you can also double-click demo/start.cmd after setup. Upload a JPG, PNG or WebP. Click **Inspect photo**. Flask runs the Seed 1 baseline RF-DETR Nano checkpoint on the local CPU. The other checkpoints support the offline research scripts.

Use the original Colab Study 3 export ending in **20261219T103417Z-1-001.zip**. The preparation command extracts the three baseline checkpoints for seed 20261213 into demo/weights and verifies their SHA-256 digests against the published run receipts. YOLO26n and Faster R-CNN use PT files. RF-DETR Nano uses its CKPT file. Keep the checkpoints separate from the source archive.

The confidence slider starts at 25%. Move it from 1% to 100% and click **Inspect photo** to apply the selected cutoff. The page shows scores as percentages. The page flags a potential defect when at least one valid box reaches the cutoff. Inspect visible damage even if the model flags no defect. Each retained box has a predicted class and detector score. The count is the number of displayed boxes. The model can assign multiple boxes to one region. The study measured detection and localization. A count or score cannot estimate severity or the area of damaged material. Treat the display as a model prediction because fresh uploads may differ from the development photographs.
