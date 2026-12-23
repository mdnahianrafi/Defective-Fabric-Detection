"""Join the current detector manifest to historical exposure and capture intake."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parent
RESEARCH = JOURNAL.parent

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

history = RESEARCH / "step8/independence_audit"
historical_roles = {}
for record in rows(history / "exposure.csv"):
    if record["v1"] or record["v2"]:
        historical_roles[record["sha256"]] = record["v2"] or "V1 assignment"
for record in rows(history / "staged.csv"):
    if record["v2"]:
        historical_roles[record["hash"]] = record["v2"]

package = JOURNAL / "colab/study3/colab_597"
bundle = package / "inputs.zip"
with zipfile.ZipFile(bundle) as archive:
    manifest = json.loads(archive.read("manifest.json"))
assert len({entry["sha256"] for entry in manifest["items"]}) == 692
assert digest(bundle) == "b6b258a27463536ab7178b2c066cfe80a46c9b6ddfe9b71ccd063069926990cb"
fit = {item["sha256"] for item in manifest["items"] if item["split"] == "train"}
dev = {item["sha256"] for item in manifest["items"] if item["split"] != "train"}

lock = RESEARCH / "step7/evaluation_lock/manifest_v2.json"
assert digest(lock) == lock.with_suffix(".sha256").read_text().split()[0]
reserved = load_json(lock)["items"]
assert len(reserved) == len({row["sha256"] for row in reserved}) == 128
assert all(item["sha256"] in historical_roles for item in reserved)
for (source,label), number in sorted(Counter((item["cohort"],item["label"]) for item in reserved).items()):
    print("Reserved", source, label, number)
print("Reserved exact overlap with Study 3", sum(r["sha256"] in fit for r in reserved),
      "fitting and", sum(r["sha256"] in dev for r in reserved), "development")
all_history = {r["sha256"] for r in rows(history / "exposure.csv")} | {
    r["hash"] for r in rows(history / "staged.csv")}
assert len(all_history) == len(historical_roles) == 6061

capture = JOURNAL / "study3_capture"
registered = rows(capture / "capture_log.csv")
intake = load_json(capture / "intake_report.json")
paths = {p.name: p for p in (capture / "photos").iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".tif",".webp"}}
assert set(paths) == {r["filename"] for r in registered}
assert len({digest(p) for p in paths.values()}) == 12
assert not {digest(p) for p in paths.values()} & (all_history | fit | dev)
assert intake["summary"]["approved_groups"] == 0
assert all(not r["parent_roll_or_garment"] and not r["specimen_id"] for r in registered)
print("Unqualified internet images", dict(Counter(r["proposed_label"] for r in registered)))

with (HERE / "class_coverage.csv").open("w", encoding="utf8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["class", "baseline_fit_photos", "diverse_fit_photos",
                     "pathirana_development_photos", "project_naive_verified_photos",
                     "project_naive_verified_groups"])
    for name in ["background", *manifest["classes"]]:
        same = [r for r in manifest["items"] if r["target"] == name]
        fit_counts = [sum(r["split"] == "train" and r["role"] in {"shared", arm+"_only"} for r in same)
                      for arm in ("baseline", "diverse")]
        writer.writerow([name, *fit_counts, sum(r["split"] == "panel" for r in same), 0, 0])
print("Registered pools verified. No scoring or training.")
