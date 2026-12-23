"""Recompute the archived Study 3 metrics without GPU or original photos."""
from pathlib import Path
import hashlib
import json
import math

from metrics import evaluate

root = Path(__file__).resolve().parents[1] / "evidence/study3"

def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    return a == b

refs = json.loads((root / "reference.json").read_text(encoding="utf8"))
markers = sorted(root.glob("*/complete.json"))
assert len(markers) == 10 and len(refs["items"]) == 80
for marker in markers:
    mark = json.loads(marker.read_bytes())
    for name in ("predictions.json", "metrics.json"):
        raw = marker.with_name(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == mark["hashes"][name], marker.parent.name
    pred = json.loads(marker.with_name("predictions.json").read_bytes())
    expected = json.loads(marker.with_name("metrics.json").read_bytes())
    actual = evaluate(refs["items"], pred, refs["classes"])
    assert close(actual, expected), marker.parent.name
    print(f"{marker.parent.name}: verified {len(pred)} predictions and all metrics")
