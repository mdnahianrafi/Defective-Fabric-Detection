"""Build an offline Colab planning notebook and check the previous pilot score table."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from photo_metrics import photo_metrics

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def pilot_replay():
    cases = read(JOURNAL.parent / "step8/experiment_b_split/A_B_cases.csv")
    assert len(cases) == len({r["case"] for r in cases}) == 62
    results = []
    for panel in ("Liu", "Pathirana", "Combined"):
        subset = [r for r in cases if panel == "Combined" or r["source"] == panel]
        truth = {r["case"]: "non-defective" if r["target"] == "background" else "defective"
                 for r in subset}
        for arm in ("a", "b"):
            calls = {r["case"]: "defective" if int(r[arm + "_boxes"]) else "non-defective"
                     for r in subset}
            scores = photo_metrics(truth, calls)
            results.append(dict(panel=panel, pilot=arm.upper(), **scores))
    assert [(r["TP"], r["TN"], r["FP"], r["FN"]) for r in results[-2:]] == [
        (26, 25, 4, 7), (22, 28, 1, 11)]
    write("pilot_replay.csv", results)
    return results


def schedule(config):
    rows = read(JOURNAL / "runs.csv")
    expected = set(itertools.product(config["models"], config["seeds"], config["arms"]))
    assert len(rows) == len(expected) == len({r["run_id"] for r in rows}) == 18
    assert {(r["model"], int(r["seed"]), r["arm"]) for r in rows} == expected
    assert all(r["status"] == "BLOCKED" for r in rows)
    for first, second in zip(rows[::2], rows[1::2]):
        assert all(first[k] == second[k] for k in ("pair","model","seed"))
        assert first["arm"] != second["arm"]
    planned = [dict(order=i, pair=r["pair"], run_id=r["run_id"], model=r["model"],
                    seed=int(r["seed"]), arm=r["arm"], proposed_epochs=config["proposed_epochs"],
                    status="PLAN ONLY") for i,r in enumerate(rows,1)]
    write("schedule.csv", planned)
    return planned


def verify_pool():
    base = read(JOURNAL / "candidate_review.csv")
    additions = read(JOURNAL / "scene_check/proposed_additions.csv")
    held = read(JOURNAL / "dispute_hold.csv")
    hashes = {r["sha256"] for r in base + additions}
    assert len(hashes) == len(base) + len(additions) == 1051
    assert len(held) == 152 and hashes.isdisjoint({r["sha256"] for r in held})
    assert Counter(r["source"] for r in additions) == {"Islam":15, "Pathirana":45}
    assert Counter(r["source"] for r in base if r["target"] == "background") == {
        "Liu":32, "Islam":12, "Pathirana":46}
    audit = read(JOURNAL / "reassessment/expanded_candidates.csv")
    clean = [r for r in audit if r["target"]=="background" and r["source"]!="Liu"]
    assert len(clean)==58 and len({r["review_component"] for r in clean})==51


def cell(kind, source):
    data = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(keepends=True))
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    return data


def build():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    cfg = json.loads((JOURNAL / "design.json").read_bytes())
    assert cfg["training_enabled"] is False and cfg["approved_training_manifests"] is None
    assert (cfg["full_image_target"], cfg["operating_confidence"], cfg["max_detections"]) == (640,.25,100)
    verify_pool()
    plan = schedule(cfg)
    pilot = pilot_replay()
    cells = [
        cell("markdown", """# Fabric inspection · Colab setup check
Run all cells in a CPU runtime for a dry run. A GPU runtime also reports its device. This notebook checks the proposed schedule and photo decision logic using illustrative detections and recorded pilot counts. It contains no fitting commands or private photographs. Every journal run is pending.

**Question**  Does replacing 15 clean lattice photos with 15 clean printed photos change false alarms and the ability to find real defects? Each architecture gets the same development cases in both conditions. Compare within each pair first."""),
        cell("code", """import sys, shutil, subprocess
from importlib import metadata
print("Python", sys.version.split()[0])
for package in ("torch", "torchvision", "ultralytics", "rfdetr"):
    try:
        print(package, metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package, "absent in this runtime")
if shutil.which("nvidia-smi"):
    result = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"],
                            capture_output=True, text=True)
    print(result.stdout or result.stderr)
else:
    print("GPU utility unavailable. CPU is sufficient for these checks.")
print("Local free space in GiB", round(shutil.disk_usage(".").free/2**30, 1))"""),
        cell("markdown", """## Proposed schedule
Use a dedicated, version-pinned runtime per architecture when training is approved. Preserve the order within each pair. An interrupted session resumes the same run ID. The 1,051 slots per condition include 15 pending lattice approvals for baseline and precede validation and exclusions."""),
        cell("code", "schedule = " + json.dumps(plan,indent=2) + """
for run in schedule:
    print(run['order'], run['run_id'], run['status'])
print("Proposed epochs across runs", sum(r["proposed_epochs"] for r in schedule))"""),
        cell("markdown", """## Shared photo verdict
Each detector supplies real coordinates, type and score for each candidate box. A valid empty result produces a non-defective verdict. A failed image or missing prediction raises an error. The maximum defect score is a ranking signal. Clean confidence would need separate calibration."""),
        cell("code", (HERE / "photo_metrics.py").read_text(encoding="utf8")),
        cell("code", """options = dict(width=640, height=640, labels={"visible_stain"})
def example(score):
    return {"type":"visible_stain", "score":score, "xyxy":[21,44,66,85]}

for case, boxes, expected in [
    ("empty", [], "non-defective"),
    ("low", [example(0.24)], "non-defective"),
    ("boundary", [example(0.25)], "defective"),
    ("multiple", [example(0.12),example(0.83)], "defective"),
]:
    result = photo_verdict(case, boxes, completed=True, **options)
    assert result["verdict"] == expected
    print(case, result["verdict"], result["max_defect_score"])
for completed, boxes in [(False, []), (True, None), (True, [example(float("nan"))])]:
    try:
        photo_verdict("error", boxes, completed=completed, **options)
    except ValueError:
        continue
    raise AssertionError("Invalid output was counted as a verdict")"""),
        cell("markdown", """## Prior A and B development results
These counts come from the same 62 pilot photos, with 23 clean Liu photos and 39 Pathirana photos. The combined rows illustrate a particular sample mix. The pilots used different training sizes. They provide context for choosing metrics. They do not measure the proposed matched intervention."""),
        cell("code", "pilot = " + repr(pilot) + """
for row in pilot:
    print(row["pilot"], row["panel"], {k: row[k] for k in (
        "TP","TN","FP","FN","accuracy","balanced_accuracy","defect_recall",
        "specificity","defect_f1","clean_f1","false_alarm_rate")})"""),
        cell("markdown", """## Before launching
1. Approve the matched lattice slots and the common grouped validation panel with clean and defective photos. Seal the class map, labels, exclusions and hashes.
2. Check that each adapter retains empty targets and maps boxes through the actual input resize correctly. Verify paired initialization, update counts and checkpoint recovery.
3. Run one scheduled fit at a time. Save two verified resumable checkpoints and an immutable epoch-50 result. Score the same validation cases from the final weights.
4. Report false alarms and misses together with localization. Keep a future independent held-out test outside the development package."""),
    ]
    for index, item in enumerate(cells):
        item["id"] = f"fabric-{index:02}"
    doc = dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{
        "name":"python3","language":"python","display_name":"Python 3"}},cells=cells)
    target = HERE / "Journal_Colab_Plan.ipynb"
    target.write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n",encoding="utf8")
    print(target.name, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=="__main__":
    build()
