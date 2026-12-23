"""Version the box references and export exclusions for future split checks."""
import hashlib
import json
import re
import runpy
from collections import Counter
from pathlib import Path


OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parent.parent
AUDIT = runpy.run_path(str(RESEARCH / "step5/verify_sources.py"))
read_rows = AUDIT["read_rows"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = OUT / "manifest.json"
    original_hash = digest(original)
    assert original_hash == (OUT / "manifest.sha256").read_text().split()[0]
    manifest = json.loads(original.read_bytes())
    groups = read_rows(RESEARCH / "step2/provisional_groups.csv")
    pairs = read_rows(RESEARCH / "step5/pair_screen.csv")
    scene = AUDIT["scene_groups"](groups, pairs)
    stage = Path(manifest["source_roots"]["aitex_staging"])
    data = RESEARCH.parent / manifest["source_roots"]["local_dataset"]
    staged_defects = {r["path"] for r in read_rows(RESEARCH / "step5/aitex_native_codes.csv")}
    series = re.compile(r"^IMG-20240501-WA\d{4}", re.I)
    by_id = {r["id"]: r for r in manifest["items"]}
    assert len(by_id) == len(manifest["items"]) == 128
    old_groups = set(manifest["locked_groups"])
    assert len(old_groups) == 128
    test_hashes = {r["sha256"] for r in manifest["items"]}
    assert len(test_hashes) == 128
    for r in manifest["items"]:
        root = data if r["root"] == "local_dataset" else stage
        assert digest(root / r["path"]) == r["sha256"]
        for mask in r.get("masks", []):
            assert digest(stage / mask["path"]) == mask["sha256"]
    by_id["image_2048"]["box_reference_amendment"] = {
        "add": [dict(label="broken_button", x_min=205, y_min=202, x_max=275, y_max=262,
                     basis="Source box visually confirmed on the upper broken button. Rounded outward.")]
    }
    by_id["image_2072"]["box_reference_amendment"] = {
        "ignore_regions": [dict(label="broken_button", x_min=213, y_min=556, x_max=344, y_max=640,
                                basis="Partly obscured and cut off at frame edge. Source box clipped to image.")]
    }
    assert all(0 <= b["x_min"] < b["x_max"] <= 640 and 0 <= b["y_min"] < b["y_max"] <= 640
               for i in ("image_2048","image_2072")
               for boxes in by_id[i]["box_reference_amendment"].values() for b in boxes)
    cuff_groups = {
        scene[r["group_id"]] for r in groups
        if re.match(r"^IMG-20240501-WA00(?:0[89]|1[0-6])", Path(r["path"]).name, re.I)
    }
    assert {by_id[i]["group"] for i in ("image_2048","image_2072")} <= cuff_groups
    for r in manifest["items"]:
        r["scoring_family"] = "islam_cuff_WA0008_WA0016" if r["group"] in cuff_groups else r["group"]
    series_groups = {scene[r["group_id"]] for r in groups if series.match(Path(r["path"]).name)}
    ambiguous_groups = {scene[p[k]] for p in pairs if p["review_decision"] == "uncertain"
                        for k in ("group_a", "group_b")}
    quarantine = {r["group"] for r in manifest["quarantined_reference_cases"]}
    fabrics = set(manifest["aitex_held_out_fabric_codes"])
    guarded_groups = old_groups | series_groups | ambiguous_groups | quarantine
    held_fabric_groups = {scene[r["group_id"]] for r in groups if r["path"] in staged_defects
                          and Path(r["path"]).stem.split("_")[-1] in fabrics}
    guarded_groups |= held_fabric_groups
    blocked = [r["path"] for r in groups if scene[r["group_id"]] in guarded_groups or r["sha256"] in test_hashes]
    blocked_set = set(blocked)
    assert all(r["path"] in blocked_set for r in manifest["items"] if r["root"]=="local_dataset")
    remaining = [r for r in groups if r["path"] not in blocked_set]
    assert not ({scene[r["group_id"]] for r in remaining} & guarded_groups)
    assert not ({r["sha256"] for r in remaining} & test_hashes)
    prior = {scene[r["group_id"]] for r in read_rows(RESEARCH / "step3/custody_only/sample_key.csv")}
    prior |= {r["group_id"] for r in json.loads((RESEARCH / "step6/custody_only/sample_key.json").read_bytes())["records"]}
    assert not (old_groups & prior)
    assert {(r["id"], r["path"], r["sha256"]) for r in manifest["items"]} == {
        (r["id"], r["path"], r["sha256"]) for r in json.loads(original.read_bytes())["items"]
    }
    summary = dict(
        images=len(manifest["items"]),
        scoring_families_by_cohort={c:len({r["scoring_family"] for r in manifest["items"] if r["cohort"]==c})
                                   for c in ("Islam","Pathirana","AITEX")},
        local_paths_excluded=len(blocked),
        local_paths_outside_exclusions_by_folder=Counter(r["folder"] for r in remaining),
        extra_series_groups=len(series_groups-old_groups),
        earlier_review_groups_in_held_capture_series=len(prior & series_groups),
        locked_series_ids=[r["id"] for r in manifest["items"] if r["group"] in series_groups],
    )
    manifest.update(version=2, previous_manifest_sha256=original_hash, verification=summary,
                    fit_and_tuning_exclusions=dict(local_paths=sorted(blocked), groups=sorted(guarded_groups),
                        exact_image_sha256=sorted(test_hashes), aitex_all_roots_fabric_codes=sorted(fabrics),
                        islam_capture_series="IMG-20240501-WA", liu_folders_held_for_source_check=["lattice","printed"]))
    target=OUT / "manifest_v2.json"
    target.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    (OUT / "manifest_v2.sha256").write_text(digest(target)+"  manifest_v2.json\n",encoding="ascii")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
