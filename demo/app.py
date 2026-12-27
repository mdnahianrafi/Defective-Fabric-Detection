"""Local inspection demo for the RF-DETR Nano baseline."""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

from flask import Flask, abort, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence" / "study3"
WEIGHTS = HERE / "weights"
MODELS = {
    "yolo": ("YOLO26n", "YOLO26n_20261213_baseline", "fit/weights/last.pt"),
    "faster": ("Faster R-CNN", "FasterRCNN_ResNet50_FPN_v2_20261213_baseline", "last.pt"),
    "rf": ("RF-DETR Nano", "RF_DETR_Nano_20261213_baseline", "last.ckpt"),
}
CLASSES = json.loads((EVIDENCE / "reference.json").read_text(encoding="utf8"))["classes"]
SESSION_LOCK = Lock()
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=12 * 1024 * 1024,
                  TRUSTED_HOSTS=["127.0.0.1", "localhost"])
Image.MAX_IMAGE_PIXELS = 25_000_000
active = None


def checkpoint(key):
    _, run, relative = MODELS[key]
    receipt = json.loads((EVIDENCE / run / "complete.json").read_text(encoding="utf8"))
    filename = Path(relative).name
    hashes = receipt["hashes"]
    return WEIGHTS / run / filename, hashes[relative] if relative in hashes else hashes[filename]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_weights(archive):
    """Extract only the expected checkpoint entries and check their study digests."""
    with ZipFile(archive) as bundle:
        for key, (name, run, relative) in MODELS.items():
            destination, wanted = checkpoint(key)
            if destination.is_file() and digest(destination) == wanted:
                print(f"Verified {name}")
                continue
            member, = [n for n in bundle.namelist() if n.endswith(f"/{run}/{relative}")]
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".partial")
            try:
                with bundle.open(member) as source, temporary.open("wb") as target:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)
                if digest(temporary) != wanted:
                    raise ValueError(f"{name} checkpoint failed the study digest check.")
                temporary.replace(destination)
                print(f"Prepared {name}")
            finally:
                temporary.unlink(missing_ok=True)


def load_detector(key):
    path, wanted = checkpoint(key)
    if not path.is_file() or digest(path) != wanted:
        raise ValueError("The study checkpoint is missing or failed verification. Run the weight preparation command.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".runtime"))
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    from torchvision.transforms.functional import to_tensor

    if key == "yolo":
        from ultralytics import YOLO
        model = YOLO(str(path))
        if [model.names[i] for i in range(len(model.names))] != CLASSES:
            raise ValueError("YOLO class order differs from the study manifest.")

        def predict(canvas):
            boxes = model.predict(canvas, imgsz=640, conf=.001, max_det=100,
                                  device="cpu", verbose=False)[0].boxes
            return zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist())

    elif key == "faster":
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                num_classes=len(CLASSES)+1, min_size=640, max_size=640,
                box_score_thresh=.001, box_detections_per_img=100)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        model.eval()

        def predict(canvas):
            output = model([to_tensor(canvas)])[0]
            return zip(output["boxes"].tolist(), output["scores"].tolist(), (output["labels"]-1).tolist())

    else:
        from rfdetr import RFDETRNano
        # RF-DETR reloads the configured detector from the verified study checkpoint.
        model = RFDETRNano.from_checkpoint(str(path), trust_checkpoint=True, device="cpu")
        if list(model.class_names) != CLASSES:
            raise ValueError("RF-DETR class order differs from the study manifest.")

        def predict(canvas):
            output = model.predict(canvas, threshold=.001)
            return ((box, score, k) for box, score, k in zip(output.xyxy.tolist(),
                    output.confidence.tolist(), output.class_id.tolist()) if k != len(CLASSES))

    @torch.inference_mode()
    def run(canvas):
        return list(predict(canvas))

    def parameter_count():
        network = model
        while not isinstance(network, torch.nn.Module):
            network = network.model
        return sum(parameter.numel() for parameter in network.parameters())

    run.parameter_count = parameter_count
    return run


def inspect_image(photo, model_key, cutoff):
    global active
    w, h = photo.size
    # Match the notebook's resize and padding before detector-specific inference.
    scale = 640 / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (640-a)//2, (640-b)//2
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(photo.resize((a, b), Image.Resampling.BILINEAR), (left, top))
    with SESSION_LOCK:
        if active is None or active[0] != model_key:
            active = None
            active = model_key, load_detector(model_key)
        predictions = active[1](canvas)
    detections = []
    for coords, score, k in predictions:
        if len(coords) != 4 or not all(math.isfinite(x) for x in coords):
            raise ValueError("The detector returned an invalid box.")
        if not (0 <= score <= 1 and 0 <= k < len(CLASSES)):
            raise ValueError("The detector returned an invalid score or class.")
        box = [min(1, max(0, (x-offset)/size)) for x, offset, size in
               zip(coords, (left, top, left, top), (a, b, a, b))]
        if score >= cutoff and box[0] < box[2] and box[1] < box[3]:
            detections.append({"box": box, "score": score, "label": CLASSES[k].replace("_", " ")})
    detections.sort(key=lambda item: -item["score"])
    return detections[:100]


@app.get("/")
def index():
    return send_file(HERE / "index.html", max_age=0)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Choose an image smaller than 12 MB."), 413


@app.post("/inspect")
def inspect_upload():
    if request.headers.get("X-Fabric-Demo") != "1":
        abort(403)
    key, cutoff = "rf", 0.25
    if request.form.get("model", key) != key:
        return jsonify(error="This page uses RF-DETR Nano."), 400
    try:
        cutoff = float(request.form.get("threshold", cutoff))
        if not 0.01 <= cutoff <= 1.0:
            raise ValueError
    except ValueError:
        return jsonify(error="Choose a confidence cutoff from 1% to 100%."), 400
    upload = request.files.get("photo")
    if upload is None:
        return jsonify(error="Select a fabric photograph."), 400
    try:
        with Image.open(upload.stream, formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("Image exceeds pixel limit.")
            photo = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return jsonify(error="Choose a valid JPG, PNG or WebP image up to 25 megapixels."), 400
    try:
        detections = inspect_image(photo, key, cutoff)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        app.logger.exception("Detector failed")
        message = ("Install the demo dependencies for this detector." if isinstance(error, ImportError)
                   else "The detector could not run. Check the local terminal and the checkpoint setup.")
        return jsonify(error=message), 503
    photo.thumbnail((1600, 1600))
    preview = io.BytesIO()
    photo.save(preview, format="JPEG", quality=88)
    return jsonify(model=MODELS[key][0], threshold=cutoff, detections=detections,
                   width=photo.width, height=photo.height,
                   image=base64.b64encode(preview.getvalue()).decode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-weights", type=Path, metavar="STUDY_EXPORT_ZIP")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.prepare_weights:
        prepare_weights(args.prepare_weights)
    else:
        app.run(host="127.0.0.1", port=args.port, debug=False)

