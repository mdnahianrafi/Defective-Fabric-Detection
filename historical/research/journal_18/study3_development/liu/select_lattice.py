"""Select clean Liu slots for the paired journal development roster."""
import hashlib
import itertools
import json
import sys
from collections import Counter

from PIL import Image, ImageOps
from preview import HERE, JOURNAL, ROOT, read

sys.path.insert(0,str(JOURNAL/"scene_check"))
from links import G, R, S, bad, by_path, excluded
sys.path.insert(0,str(S))
from similarity import orientations

EXCLUSIONS = {
    4:"Very dark exposure limits inspection",
    5:"Isolated bright speck",
    9:"Pale loose fiber at the upper left",
    14:"Pale edge artifact at the lower border",
    18:"Loose pale strands near left edge",
}


def save(name, rows):
    import csv
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    queue = read(JOURNAL/"lattice_queue.csv")
    assert list(map(int,(r["rank"] for r in queue)))==list(range(1,46))
    base = read(JOURNAL/"candidate_review.csv")
    add = read(JOURNAL/"scene_check/proposed_additions.csv")
    eval_rows = read(HERE.parent/"development_panel.csv")
    history = {r["path"]:r for r in read(S/"independence_audit/exposure.csv") if r["source"]=="Liu"}
    prospect = {r["path"]:r for r in base+add+eval_rows}
    groups_in_use = {by_path[p] for p in prospect}
    known = {r["path"]:r for r in map(json.loads,(R/"step2/image_features.jsonl").read_text(
        encoding="utf8").splitlines())}
    comparisons = [(p,int(f["phash"],16)) for p,f in known.items()
                   if p in prospect or by_path[p] in bad or f["sha256"] in excluded]
    existing_bytes = {r["sha256"] for r in prospect.values()} | excluded
    existing_pixels = {f["pixel_sha256"] for p,f in known.items()
                       if p in prospect or by_path[p] in bad or f["sha256"] in excluded}
    prior_lattice = [r for r in base if r["source"]=="Liu" and r["proposed_use"]=="shared"]
    printed = [r for r in base if r["source"]=="Liu" and r["proposed_use"]=="diverse_only"]
    assert len(prior_lattice)==17 and len(printed)==15
    selected, review, pair_hashes = [], [], []
    for row in queue[:24]:
        rank = int(row["rank"])
        p = row["path"]
        meta = history[p]
        assert "/lattice/" in p and meta["liu_screen_survivor"]=="1"
        assert not any(meta[k] for k in ("screen","ab","reserved"))
        data = (ROOT/p).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        assert sha==row["sha256"]==meta["sha256"]==known[p]["sha256"]
        with Image.open(ROOT/p) as photo:
            pix = ImageOps.exif_transpose(photo).convert("RGB")
            assert pix.size==(int(row["width"]),int(row["height"]))
            digest = hashlib.sha256(str(pix.size).encode()+pix.tobytes()).hexdigest()
        g = by_path[p]
        assert g==meta["group_id"]==row["group"] and digest==known[p]["pixel_sha256"]
        assert g not in bad | groups_in_use and sha not in existing_bytes and digest not in existing_pixels
        vectors = orientations(ROOT/p)
        assert vectors[0]==int(known[p]["phash"],16)
        matches = [(d,q) for q,v in comparisons if (d:=min((v^n).bit_count() for n in vectors))<=12]
        graph_hits = (set(G[g]) - {g}) & (bad|groups_in_use)
        note = EXCLUSIONS.get(rank,"No visible target defect in whole photo")
        status = "excluded" if rank in EXCLUSIONS else "reserve"
        if rank==2:
            hold = by_path["Defective_Fabric/stain/23.jpg"]
            assert graph_hits=={hold} and hold not in bad
            graph_hits.remove(hold)
            note += ". The single stored Pathirana match shows a different weave and pattern on inspection"
        if rank not in EXCLUSIONS and (graph_hits or matches):
            status = "similarity hold"
            note = repr((sorted(graph_hits),matches))
        elif rank not in EXCLUSIONS and len(selected)<15:
            for rank2,v in pair_hashes:
                assert min((a^b).bit_count() for a,b in itertools.product(v,vectors))>12, (rank,rank2)
            pair_hashes.append((rank,vectors))
            status = "selected"
            selected.append(dict(case=f"JL{rank:02}",rank=rank,source="Liu",target="background",
                path=p,sha256=sha,pixel_sha256=digest,group=g,width=row["width"],height=row["height"],
                older_classifier_role=meta["v2"],visual_review="assistant",training_release=0))
            existing_bytes.add(sha)
            existing_pixels.add(digest)
            groups_in_use.add(g)
        review.append(dict(rank=rank,path=p,status=status,note=note,
                           older_classifier_role=meta["v2"]))
    assert len(selected)==15
    save("visual_decisions.csv",review)
    save("baseline_lattice.csv",selected)
    new_ids = {r["case"] for r in selected}
    assert not {r["case"] for r in base+add} & new_ids
    roster = [dict(case=r["case"],source=r["source"],target=r["target"],path=r["path"],
                   sha256=r["sha256"],group=by_path[r["path"]],role=r["proposed_use"],training_release=0)
              for r in base]
    targets = {r["case"]:r["target"] for r in read(JOURNAL/"reassessment/expanded_candidates.csv")}
    targets.update({r["case"]:"visible_stain" for r in add if r["source"]=="Pathirana"})
    for r in add:
        assert targets[r["case"]]!="background"
        roster.append(dict(case=r["case"],source=r["source"],target=targets[r["case"]],
                           path=r["path"],sha256=r["sha256"],group=by_path[r["path"]],
                           role="shared",training_release=0))
    roster.extend(dict(case=r["case"],source="Liu",target="background",path=r["path"],sha256=r["sha256"],
                       group=r["group"],role="baseline_only",training_release=0) for r in selected)
    assert len(roster)==len({r["sha256"] for r in roster})==1066
    for arm in ("baseline","diverse"):
        items = [r for r in roster if r["role"] in {"shared",arm+"_only"}]
        assert len(items)==1051
        assert Counter(r["source"] for r in items if r["target"]=="background")=={
            "Liu":32, "Islam":12, "Pathirana":46}
        assert not {r["sha256"] for r in items} & {r["sha256"] for r in eval_rows}
        assert not {r["group"] for r in items} & {r["group"] for r in eval_rows}
        assert not {r["sha256"] for r in items} & excluded
        save(arm+"_candidates.csv",items)
    assert json.loads((JOURNAL/"design.json").read_bytes())["training_enabled"] is False
    assert len(read(JOURNAL/"runs.csv"))==18 and all(r["status"]=="BLOCKED"
                                                  for r in read(JOURNAL/"runs.csv"))
    print("Selected", [r["rank"] for r in selected], "from",len(review),"reviewed originals")
    print("Queue status",Counter(r["status"] for r in review),"historical roles",
          Counter(r["older_classifier_role"] for r in selected))
    print("Both arms have 1051 conditional slots. The evaluation panel and disputed files remain separate.")


if __name__=="__main__":
    main()
