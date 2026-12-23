"""Recount the v1 evidence. Never assign images, update labels, fit or predict."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, digest):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, f"Changed evidence: {path}")
    return json.loads(raw)


def validate_registry(cfg, registry, pilot):
    check(cfg["status"]=="proposal" and cfg["training_authorized_by_this_file"] is False,
          "This audit is for the proposal only")
    keys = {r["key"]: r for r in registry}
    check(len(registry) == len(keys) and all(keys), "Missing or duplicate class key")
    check(all(r["role"] in {"priority","candidate","hold","control","reliability"}
              and r["definition"] and r["decision_needed"] for r in registry), "Incomplete class rule")
    ids = [r for r in registry if r["pilot_id"] != ""]
    check(len(ids) == len(pilot["classes"]), "Pilot registry incomplete")
    for i, label in enumerate(pilot["classes"]):
        check([r["source_label"] for r in ids if r["pilot_id"] == str(i)] == [label],
              f"Pilot class mapping changed at ID {i}")
    primary = cfg["primary"]
    models = primary["candidate_models"]
    check(len({m["id"] for m in models}) == len(models), "Model ID repeated")
    targets = set()
    for m in primary["candidate_models"]:
        check(len(m["targets"]) == len(set(m["targets"])), "Duplicate target")
        for k in m["targets"]:
            check(k in keys and keys[k]["source"] in m["sources"] and
                  keys[k]["role"] in {"priority", "candidate"}, f"Invalid model target {k}")
            targets.add(k)
    priority = {k for k,r in keys.items() if r["role"]=="priority"}
    check(set(primary["priority_targets"]) == priority and priority <= targets,
          "Priority list and registry differ")
    check(keys[cfg["reliability"]["strip_detector_target"]]["role"] == "reliability",
          "Strip detector must stay separate")
    check(cfg["exposure"]["target"] in targets, "Unknown exposure target")
    seeds = cfg["development"]["candidate_seeds"]
    check(len(set(seeds)) == len(seeds) and seeds, "Training seed list invalid")
    scores = cfg["scoring"]
    check(0 < scores["match_iou"] <= 1 and 0 < scores["ignore_prediction_area_fraction"] <= 1,
          "Invalid matching or ignore fraction")
    check(scores["ap_iou_percent"] == list(range(50,96,5)), "AP metric definition changed")
    check(0 < cfg["reliability"]["strip_recall_floor"] <= 1, "Invalid strip recall target")


def islam_labels():
    # Read only COCO metadata from the verified source archive.
    archive = next((ROOT/"step1/raw/islam").glob("*.coco.zip"))
    with archive.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    check(h.hexdigest()=="7571b4bf09c8350798c9f26822394c298d44c568d512184e90ac1e994c302523",
          "Source archive changed")
    by_member = defaultdict(set)
    with ZipFile(archive) as z:
        for split in ("train", "valid", "test"):
            ann = json.loads(z.read(f"{split}/_annotations.coco.json"))
            names = {a["id"]:a["name"] for a in ann["categories"]}
            files = {a["id"]:a["file_name"] for a in ann["images"]}
            for box in ann["annotations"]:
                by_member[split+"/"+files[box["image_id"]]].add(names[box["category_id"]])
    return by_member


def reviews(scene, role):
    result = []
    for step, subdir, filename, field in [
        (3,"4c8b3a4a09fc","reviewer_A_labels_original.json","submission_sha256"),
        (6,"718cd5ae5f2b","step6_reviewer_A_labels (3).json","sha256")
    ]:
        base = ROOT/f"step{step}"
        folder = base/"submissions"/subdir
        answers = verified(folder/filename, read(folder/"validation.json")[field])["records"]
        key = base/"custody_only/sample_key"
        items = rows(key.with_suffix(".csv")) if step == 3 else read(key.with_suffix(".json"))["records"]
        check(set(answers)=={r["image_id"] for r in items}, "Review keys differ")
        for r in items:
            if r.get("folder") not in ("fabric_defect","stain","defect_free"):
                continue
            ident = r["image_id"]
            a = answers[ident]
            g = scene[r["group_id"]] if step == 3 else r["group_id"]
            source = "Islam" if r["folder"] == "fabric_defect" else "Pathirana"
            check(g in role, f"Group absent for {ident}")
            boxes = [o["label"] for o in a["objects"] if o["uncertain"]=="no"]
            # A positive verdict and a non-ambiguous box are both necessary.
            clear = a["verdict"]=="target_defect_visible" and a["ambiguous"]=="no"
            ref = r.get("reference",r["folder"])
            if isinstance(ref,list):
                ref = "+".join(sorted({o["label"] for o in ref}))
            result.append(dict(step=step, image=ident, source=source, group=g,
                               split_status=role[g], reference=ref, verdict=a["verdict"],
                               ambiguous=a["ambiguous"], box_labels="|".join(boxes),
                               positive_candidate_labels="|".join(boxes) if clear else ""))
    return result


def main():
    cfg = read(HERE/"protocol.json")
    reg = rows(HERE/"classes.csv")
    lock = verified(ROOT/cfg["reference_manifest"],cfg["reference_sha256"])
    e = lock["fit_and_tuning_exclusions"]
    held_codes = set(e["aitex_all_roots_fabric_codes"])
    check(held_codes==set(cfg["reliability"]["held_fabric_codes"]), "Held fabric code mismatch")
    pilot = ROOT/cfg["pilot"]
    digests = {line.split()[1]:line.split()[0] for line in (pilot/"checksums.sha256").read_text().splitlines()}
    def artifact(name):
        return verified(pilot/name,digests[name])
    meta, split = artifact("summary.json"), artifact("assignments.json")
    check(meta["lock_sha256"]==cfg["reference_sha256"],"Pilot reference mismatch")
    validate_registry(cfg,reg,meta)
    groups = rows(ROOT/"step2/provisional_groups.csv")
    scene = runpy.run_path(str(ROOT/"step5/verify_sources.py"))["scene_groups"](
        groups,rows(ROOT/"step5/pair_screen.csv"))
    by_path = {r["path"]:scene[r["group_id"]] for r in groups}
    excluded = set(e["groups"])
    paths, hashes = set(e["local_paths"]),set(e["exact_image_sha256"])
    for r in groups:
        if r["path"] in paths or r["sha256"] in hashes or e["islam_capture_series"].lower() in r["path"].lower():
            excluded.add(by_path[r["path"]])
    check(all(i["group"] in excluded and i["sha256"] in hashes for i in lock["items"]),
          "Reservation protection incomplete")
    screened = {r["provisional_family"] for r in rows(ROOT/"step7/islam_pair_feasibility/candidate_pairs.csv")}
    held = set(read(ROOT/"step8/initial_positive_only/similarity_holds.json"))
    aux = artifact("auxiliary_holds.json")
    train = {r["group"] for r in split["shared"]}
    val = {r["group"] for r in split["validation"]}
    check(not train & val and not (train|val)&(screened|held|set(aux)|excluded),"Pilot collision")
    blocks = artifact(cfg["exposure"]["candidate_blocks"])
    check(len(blocks)==cfg["exposure"]["blocks"],"Block count mismatch")
    check(cfg["exposure"]["models_per_block"]==2, "A paired comparison requires two models")
    size = cfg["exposure"]["families_per_arm_per_block"]
    check(all(len(b[k])==size for b in blocks for k in ["relative_A","score_A","relative_B","score_B"]),
          "Block allocation mismatch")
    paired = set()
    for b in blocks:
        for arm in ("A","B"):
            scores, relatives = b["score_"+arm], b["relative_"+arm]
            group_ids = {by_path[p] for p in scores}
            check(len(group_ids)==size and group_ids=={by_path[p] for p in relatives}
                  and not set(scores)&set(relatives) and not group_ids & (paired|excluded)
                  and group_ids <= screened, "Paired allocation conflict")
            paired.update(group_ids)
    role = dict.fromkeys(by_path.values(),"other")
    for name, members in [("auxiliary_hold",aux),("button_hold",held),("screened",screened),
                          ("pilot_train",train),("pilot_val",val),("excluded_v2",excluded)]:
        role.update(dict.fromkeys(members,name))
    source_labels = islam_labels()
    pools = defaultdict(set)
    original = {}
    for r in rows(ROOT/"step5/islam_matches.csv"):
        g = by_path[r["path"]]
        check(g==r["screened_group"],"Group mapping changed")
        original[r["path"]] = "+".join(sorted(source_labels[r["member"]])) or "empty"
        for label in source_labels[r["member"]]:
            pools[label].add(g)
    review = reviews(scene,role)
    keys = {r["image_id"]:r["path"] for r in rows(ROOT/"step3/custody_only/sample_key.csv")}
    pilot_paths = {r["group"]:r["path"] for k in ("shared","validation") for r in split[k]}
    keys.update({r["image_id"]:r["path"] for r in read(ROOT/"step6/custody_only/sample_key.json")["records"]
                 if r.get("folder") in ("fabric_defect","stain","defect_free")})
    for r in review:
        path = keys[r["image"]]
        check(by_path[path]==r["group"],"Reviewed group differs")
        r["reference"] = original.get(path,r["reference"])
        r["pilot_relation"] = ("same_file" if pilot_paths[r["group"]]==path else "same_group") if r["group"] in pilot_paths else ""
    seen_ids = defaultdict(list)
    for r in review:
        seen_ids[r["group"]].append(r["image"])
    queue = []
    for g in sorted(aux):
        reason = aux[g]
        conflict = by_path[reason[1]] if isinstance(reason,list) else ""
        queue.append(dict(group=g,source_labels="|".join(sorted(k for k,v in pools.items() if g in v)),
                          earlier_review_ids="|".join(seen_ids[g]),
                          reason="perceptual_match" if conflict else reason,
                          candidate_path=reason[0] if conflict else "",conflicting_path=reason[1] if conflict else "",
                          conflicting_group=conflict,conflicting_role=role.get(conflict,""),
                          hamming_distance=reason[2] if conflict else ""))
    holes = [r for r in queue if "Hole" in r["source_labels"].split("|")]
    conflicts = Counter(r["conflicting_role"] or r["reason"] for r in holes)
    local = defaultdict(set)
    for r in groups:
        local[r["folder"]].add(by_path[r["path"]])
    strips = {by_path[r["path"]] for r in rows(ROOT/"step5/aitex_native_codes.csv")
              if int(r["positive_pixels"]) and Path(r["path"]).stem.split("_")[-1] not in held_codes}
    table = ["# Evidence supporting the multiclass proposal", "",
             "Generated by [audit.py](audit.py). These counts describe candidates. No new allocation or performance estimate is implied.", "",
             "## Islam source labels by provisional group", "",
             "| Source label | Groups | v2 exclusion | Screened pairs | Prior hold | Pilot train | Pilot validation | Other holds | Unassigned outside holds |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label in meta["classes"]:
        statuses = Counter(role[g] for g in pools[label])
        nums = [len(pools[label])] + [statuses[k] for k in ("excluded_v2","screened","button_hold","pilot_train","pilot_val","auxiliary_hold","other")]
        table.append("| "+label+" | "+" | ".join(map(str,nums))+" |")
    table += ["", "A group can have more than one source label. Within a row, v2 exclusions take precedence. Other holds include similarity, filename and label checks. A hold is not proof of duplication. Never reuse pilot groups as a fresh independent test.", "",
              "### Hole groups already on hold", "",
              "The [hold index](holds_index.csv) lists the first recorded conflict or exclusion reason. A match to an excluded group may involve any exclusion, including quarantine. It need not involve a test image.", "",
              *[f"- {k} · {v}" for k,v in sorted(conflicts.items())], "",
              "## Development review evidence", "",
              "Only Steps 3 and 6 are counted. A candidate requires a positive, unambiguous image verdict and a box without an uncertainty flag. The image must also be outside the v2 exclusions. These counts can overlap pilot images or holds and do not grant training eligibility. The [review index](review_index.csv) lists the source decisions for reconciliation.", "",
              "| Source | Reviewer label | Images | Boxes | Groups | Of which outside pilot, holds and pair screen |",
              "|---|---|---:|---:|---:|---:|"]
    for r in reg:
        label = r["review_label"]
        if not label:
            continue
        cases = [x for x in review if x["source"]==r["source"] and x["split_status"]!="excluded_v2"
                 and label in x["positive_candidate_labels"].split("|")]
        count = sum(x["positive_candidate_labels"].split("|").count(label) for x in cases)
        ids = {x["group"] for x in cases}
        table.append(f"| {r['source']} | {label} | {len(cases)} | {count} | {len(ids)} | {sum(role[g]=='other' for g in ids)} |")
    table += ["", "### Candidate pools beyond the v2 exclusions", ""]
    for folder in ["stain","defect_free"]:
        remain = local[folder]-excluded
        seen = {x["group"] for x in review if x["group"] in remain}
        table.append(f"- Pathirana {folder} folder has {len(remain)} groups, including {len(seen)} previously reviewed groups. Folder membership does not confirm a label.")
    table += [f"- AITEX has {len(strips-excluded)} local mask-positive groups outside the held codes and other exclusions. This count excludes the separate source-clean archive.",
              f"- The exposure proposal covers {len(paired)} distinct groups within {len(screened)} screened groups. None is available to the primary training or validation pool.",
              "", "## Existing v2 reservation", "",
              "| Source | Reference | Images | Scoring groups |","|---|---|---:|---:|"]
    for src,lbl in sorted({(x["cohort"],x["label"]) for x in lock["items"]}):
        cases = [x for x in lock["items"] if (x["cohort"],x["label"])==(src,lbl)]
        table.append(f"| {src} | {lbl} | {len(cases)} | {len({x['scoring_family'] for x in cases})} |")
    with (HERE/"review_index.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(review[0]))
        w.writeheader()
        w.writerows(review)
    with (HERE/"holds_index.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(queue[0]))
        w.writeheader()
        w.writerows(queue)
    (HERE/"EVIDENCE.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    print(f"{len(review)} development review records, {len(lock['items'])} reserved references, {len(paired)} paired groups. No split written.")


if __name__ == "__main__":
    main()
