"""Read existing records and screen existing Liu slots. No detector dependencies."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
J = HERE.parent
R = J.parent
sys.path.insert(0, str(R / "step8"))
from similarity import orientations


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    base = read(J / "candidate_review.csv")
    extra = read(J / "scene_check/proposed_additions.csv")
    roster = base + extra
    counts = Counter((r["source"], r.get("target") == "background") for r in roster)
    print("Source and clean flag", counts)
    assert len({r["sha256"] for r in roster}) == len(roster) == 1051
    assert not {r["sha256"] for r in roster} & {r["sha256"] for r in read(J/"dispute_hold.csv")}
    # Each added file is a positive proposal. Substituting the 15 slots preserves source counts.
    majority = sum(max(counts[s, True], counts[s, False]) for s in ("Islam","Pathirana","Liu"))
    print("In-roster source majority", majority, len(roster), majority / len(roster))
    pilot = read(R/"step8/experiment_b_split/A_B_cases.csv")
    assert len(pilot) == len({r["case"] for r in pilot}) == 62
    positives = [r for r in pilot if r["target"] != "background"]
    print("Pilot source-only correct",sum((r["source"]=="Liu") == (r["target"]=="background")
                                         for r in pilot),len(pilot))
    for arm in ("a","b"):
        alarms = sum(int(r[arm+"_boxes"]) > 0 for r in positives)
        localized = sum(int(r[arm+"_matched"]) > 0 for r in positives)
        print("Alarm and localized photo counts", arm, alarms, localized, len(positives))
    pairs = read(R/"step7/islam_pair_feasibility/provisional_40_pairs.csv")
    family = {r["provisional_family"]:r["review_number"] for r in pairs}
    inventory = read(R/"step2/provisional_groups.csv")
    group = {r["path"]:r["group_id"] for r in inventory}
    conflicts = [r for r in roster if group[r["path"]] in family]
    print("Shared candidate conflicts", Counter(family[group[r["path"]]] for r in conflicts))
    pair_files = read(J/"reassessment/2_retained_pairs.csv")
    print("Family review status", Counter({r["group"]:r["decision"] for r in pair_files}.values()))
    exposure = read(R/"step8/independence_audit/exposure.csv")
    print("Reserved V2 roles", Counter(r["v2"] for r in exposure if r["reserved"]))
    liu = [r for r in inventory if r["folder"] in {"printed","lattice"}]
    repeats = Counter(r["sha256"] for r in liu)
    print("Liu file multiplicities", Counter(repeats.values()))
    queue = read(J/"lattice_queue.csv")
    existing = [r for r in base if r["source"]=="Liu"]
    candidates = existing + queue
    assert len(candidates) == len({r["sha256"] for r in candidates}) == 77
    selected = {t["sha256"] for t in candidates}
    assert len({r["pixel_sha256"] for r in liu if r["sha256"] in selected}) == 77
    print("Selected hashes with redundant copies",sum(repeats[r["sha256"]]>1 for r in candidates))
    known = {r["path"]:int(r["phash"],16) for r in
             map(json.loads,(R/"step2/image_features.jsonl").read_text().splitlines())}
    roles = {r["sha256"]:r["proposed_use"] for r in existing}
    roles.update({r["sha256"]:"queue" for r in queue})
    controls = {r["sha256"] for r in read(R/"step8/negatives_821l/liu_controls.csv")}
    assessed = {r["sha256"] for r in exposure if r["ab"]=="evaluated"}
    assert set(roles).isdisjoint(controls | assessed)
    warnings = {}
    for r in candidates:
        path = R.parent/"Dataset Images/Dataset_for_Model"/r["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        hashes = orientations(path)
        assert hashes[0] == known[r["path"]]
        for other in liu:
            if r["path"] == other["path"]:
                continue
            distance = min((v ^ known[other["path"]]).bit_count() for v in hashes)
            if distance > 12:
                continue
            h = other["sha256"]
            role = roles.get(h,"other Liu")
            if h in controls:
                role = "control"
            if h in assessed:
                role = "A/B evaluation"
            key = tuple(sorted((r["path"],other["path"])))
            if key not in warnings or distance < warnings[key]["distance"]:
                warnings[key] = dict(photo=r["path"],role=roles[r["sha256"]],
                                     neighbor=other["path"],neighbor_role=role,distance=distance)
    with (HERE/"liu_screen.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["photo","role","neighbor","neighbor_role","distance"])
        writer.writeheader()
        writer.writerows(sorted(warnings.values(),key=lambda x:x["distance"]))
    print("Liu warnings", Counter(tuple(sorted((x["role"],x["neighbor_role"]))) for x in warnings.values()))
    for comparisons in (1,3,6):
        n = next(k for k in range(1,31) if 2**(1-k) <= .05/comparisons)
        print("Two-sided exact, all favorable, first Bonferroni/Holm cutoff", comparisons,n,2**(1-n))


if __name__=="__main__":
    check()
