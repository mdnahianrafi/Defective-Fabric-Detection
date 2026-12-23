"""Audit candidate roles without releasing splits or fitting detectors."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import sys

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parent
sys.path.insert(0, str(JOURNAL / "scene_check"))
from links import (A, D, G, R, S, PHOTOS, bad, by_path, dec, excluded, inv, read)
from PIL import Image


def save(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    base = read(JOURNAL / "candidate_review.csv")
    extra = read(JOURNAL / "scene_check/proposed_additions.csv")
    proposal = base + extra
    proposed = {r["sha256"] for r in proposal}
    disputes = read(JOURNAL / "dispute_hold.csv")
    assert len(proposed) == 1051 and not proposed & {r["sha256"] for r in disputes}
    assert Counter(r["status"] for r in disputes) == {"disputed":30,"disputed unit sibling":122}
    config = json.loads((JOURNAL / "design.json").read_bytes())
    assert config["training_enabled"] is False
    assert all(config[k] is None for k in ("validation_manifest","independent_test_manifest",
                                           "approved_training_manifests"))
    runs = read(JOURNAL / "runs.csv")
    assert len(runs) == 18 and all(r["status"] == "BLOCKED" for r in runs)

    feasibility = R / "step7/islam_pair_feasibility"
    families = read(feasibility / "provisional_40_pairs.csv")
    assert len(families) == 40
    family_names = {r["provisional_family"]:r["review_number"] for r in families}
    rows_by_group = defaultdict(list)
    for r in read(A / "2_retained_pairs.csv"):
        rows_by_group[r["group"]].append(r)
    prior_screen = {r["path"]:r for r in read(A / "decisions.csv")}
    older = {r["group"] for r in inv if r["status"] == "paired reserve"} - set(family_names)
    family_checks = []
    for r in families:
        g = r["provisional_family"]
        members = rows_by_group[g]
        views = [prior_screen[r[f"candidate_image_{side}"]] for side in ("a","b")]
        assert all(v["group"] == g and v["sha256"] not in excluded for v in views)
        assert g not in bad and len({v["sha256"] for v in views}) == 2
        for side, view in zip(("a","b"),views):
            payload = (PHOTOS / view["path"]).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == view["sha256"]
            with Image.open(io.BytesIO(payload)) as im:
                im.load()
                assert im.size == (int(view["width"]),int(view["height"]))
            boxes = json.loads(view["xyxy"])
            assert view["archive_class"] == "broken_button" and len(boxes)==int(r[f"source_boxes_{side}"])
            assert all(0<=a<c<=im.width and 0<=b<d<=im.height for a,b,c,d in boxes)
        neighbors = set(G[g]) - {g}
        cross = sorted((family_names[h] for h in neighbors & family_names.keys()),key=int)
        direct = neighbors & (bad | older)
        same = {f:views[0][f] for f in ("decision","group_flags")}
        shared = [x["case"] for x in proposal if by_path[x["path"]] == g]
        if same["decision"] != "conditional paired":
            queue = "prior hold"
        elif direct or cross:
            queue = "compare linked families"
        else:
            queue = "first family review"
        family_checks.append(dict(family=r["review_number"],group=g,view_a=views[0]["case"],
            view_b=views[1]["case"],prior_decision=same["decision"],prior_flags=same["group_flags"],
            other_challenge_families=" ".join(cross),guarded_neighbor_count=len(direct),
            shared_candidate_cases=" ".join(shared),queue=queue))
    save("islam_families.csv",family_checks)

    # Folder labels are leads. Compare history and reviewed verdicts at image level.
    exposure = read(S / "independence_audit/exposure.csv")
    custody = {r["sha256"]:r for r in read(S / "experiment_b_split/pathirana_clean_custody.csv")}
    roster_by_hash = {r["sha256"]:r for r in proposal}
    path_rows = [r for r in exposure if r["source"]=="Pathirana"]
    clean_rows = [r for r in path_rows if "/defect_free/" in r["path"]]
    reviewer = {r["case"]:r for r in read(D / "candidate_status.csv")}
    new_positive = {r["sha256"] for r in reviewer.values() if r["source"]=="Pathirana" and
                    r["status"] in ("stain proposal","geometry check")}
    clean = []
    for r in clean_rows:
        meta = custody[r["sha256"]]
        g = by_path[r["path"]]
        clean.append(dict(path=r["path"],sha256=r["sha256"],group=g,
            reserved=int(bool(r["reserved"])),pilot_role=r["ab"],older_classifier_role=r["v2"],
            custody_status=meta["status"],older_review=meta["reviewed_case"],
            guarded_group=int(g in bad),direct_guarded_neighbors=len(set(G[g]) & bad),
            proposal_case=roster_by_hash.get(r["sha256"],{}).get("case","")))
    assert len(clean)==68 and len(path_rows)==458
    save("pathirana_clean_roles.csv",clean)
    leads = [r for r in clean if not r["reserved"] and not r["pilot_role"]]
    screened = [r for r in leads if not r["guarded_group"] and not r["direct_guarded_neighbors"]]
    print("Study 2 queues",Counter(r["queue"] for r in family_checks))
    print("Study 2 prior decisions",Counter(r["prior_decision"] for r in family_checks))
    print("Shared proposal conflicts",[(r["family"],r["shared_candidate_cases"])
                                        for r in family_checks if r["shared_candidate_cases"]])
    print("Study 3 clean remaining",len(leads),Counter(r["custody_status"] for r in leads))
    print("Clean after group screen",len(screened),Counter(r["custody_status"] for r in screened),
          "in proposal",sum(bool(r["proposal_case"]) for r in screened))
    print("Later positive reviews",len(new_positive),"in proposal",len(new_positive & proposed))
    print("All Pathirana classifier roles",Counter(r["v2"] for r in path_rows))
    print("Definitions verified, 30 disputes separate and 18 runs blocked")


if __name__ == "__main__":
    main()
