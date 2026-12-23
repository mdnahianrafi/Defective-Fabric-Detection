"""Verify and score the original Step 8.8 export without loading model weights."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from metrics import assess

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "Step_8_8_20261214_112629.zip"
EXPECTED = "0cf2a1dcb88f9899a30a6ba41010fc4308c4427a5f3d963403a5f2e19f1e942c"


def audit():
    if not ARCHIVE.exists():
        raise SystemExit(f"Missing original archive at {ARCHIVE}")
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Archive differs from the Colab export")
    with ZipFile(ARCHIVE) as z:
        if z.testzip() is not None:
            raise ValueError("CRC failure")
        manifest = z.read("manifest.csv")
        with ZipFile(ROOT.parent / "pilot_02/pathirana_pilot_02.zip") as source:
            if manifest != source.read("manifest.csv"):
                raise ValueError("Manifest differs from Pilot 02")
        records = list(csv.DictReader(io.StringIO(manifest.decode())))
        data = z.read("stain30/results.csv")
        rows = list(csv.DictReader(io.StringIO(data.decode()), skipinitialspace=True))
        if [int(r["epoch"]) for r in rows] != list(range(1, 31)):
            raise ValueError("Unexpected epoch sequence")
        results = {}
        for tag, expected_invalid in (("last", 56), ("best", 63)):
            recorded = json.loads(z.read(f"{tag}_geometry.json"))
            sha = hashlib.sha256(z.read(f"stain30/weights/{tag}.pt")).hexdigest()
            if sha != recorded["checkpoint_sha256"]:
                raise ValueError(f"{tag} checkpoint mismatch")
            stats = assess(json.loads(z.read(f"{tag}_predictions.json")), records)
            if stats["invalid"] != expected_invalid or stats["saturated"] != 7:
                raise ValueError(f"{tag} diagnostics differ from console")
            for case, detail in stats["cases"].items():
                for key in ("saved", "invalid_ranks", "cap_reached"):
                    if detail[key] != recorded["cases"][case][key]:
                        raise ValueError(f"{tag} {case} mismatch in {key}")
            results[tag] = dict(stats, checkpoint_sha256=sha)
    (ROOT / "results.csv").write_bytes(data)
    (ROOT / "verified_predictions.json").write_text(json.dumps(results, indent=2))
    print("Verified archive and both checkpoints. See verified_predictions.json")


if __name__ == "__main__":
    audit()
