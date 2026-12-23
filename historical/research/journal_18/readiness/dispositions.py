"""Record the Study 2 review and derive preliminary image roles."""
from collections import Counter

from check import A, D, G, HERE, JOURNAL, R, bad, by_path, excluded, read, save

OBSERVATIONS = {
    "2": ("scene hold", "Patterned trim and placket also appear in IMG_8230 and IMG_8201."),
    "5": ("scene hold", "Both views show material loss. Matching weave and folds link IMG_8373 to IMG_8404, IMG_8020 and IMG_8021."),
    "6": ("scene hold", "Plaid and the crescent-shaped remnant resemble family 71."),
    "8": ("scene and box hold", "Plaid scene needs separation from other captures. J1622 has a box disagreement."),
    "13": ("scene hold", "Several nearby files show the same distinctive patterned trim."),
    "14": ("scene hold", "Compare the ring button and plaid layout with family 21 and guarded relationships."),
    "16": ("class hold", "Bright button has a notch. The views leave fracture versus original shape unresolved."),
    "21": ("scene hold", "Ring button and plaid layout resemble family 14."),
    "26": ("scene hold", "IMG_8109 shows comparable patterned trim and placket."),
    "29": ("shortlist", "Both reviewed views show an irregular patterned fragment on the diagonal placket."),
    "34": ("scene hold", "Plaid layout and dark remnant recur in several neighboring captures."),
    "36": ("scene hold", "Plaid layout resembles family 34. IMG_7974 lies within the nearby capture sequence."),
    "45": ("class hold", "Both designated views were accepted earlier. Related J1768 was marked no defect."),
    "53": ("scene hold", "IMG_7930 has similar trim and button placement."),
    "71": ("scene hold", "Adjacent capture and similar plaid arrangement and remnant as family 6."),
}


def main():
    rows = read(HERE/"islam_families.csv")
    prior = read(JOURNAL/"candidate_review.csv")+read(JOURNAL/"scene_check/proposed_additions.csv")
    labels = {r["case"]:r for r in read(D/"comparison.csv")}
    registered = {r["case"]:r for r in read(A/"2_retained_pairs.csv")}
    geometry = read(HERE/"reviewed_family_geometry.csv")
    scene_links = [r for r in geometry if r["same_recorded_family"]=="0" and int(r["inliers"])>=6]
    assert len(scene_links)==6 and {r["case"] for r in scene_links}=={"J1760","J1761"}
    matched_groups = {r["group"] for r in scene_links}
    save("family5_scene_links.csv",scene_links)
    assert len(rows)==40 and len(OBSERVATIONS)==15
    decisions = []
    for r in rows:
        outcome, reason = OBSERVATIONS.get(r["family"], ("prior hold",r["prior_flags"] or r["prior_decision"]))
        decisions.append(dict(**r,outcome=outcome,reason=reason))
    roles = []
    for r in decisions:
        if r["outcome"] != "shortlist":
            continue
        assert r["group"] not in bad and not (set(G[r["group"]]) - {r["group"]})
        choices = [registered[r[key]] for key in ("view_a","view_b")]
        for view in choices:
            earlier = labels[view["case"]]
            assert earlier["status"]=="agreement" and earlier["assisted"]=="0"
            assert view["sha256"] not in excluded
            outside = [r for r in geometry if r["case"]==view["case"]
                       and r["same_recorded_family"]=="0" and int(r["inliers"])>=6]
            if outside:
                raise ValueError(f"Inspect possible outside relatives before assigning roles: {view['case']}")
        challenge, relative = sorted(choices,key=lambda row:row["sha256"])
        roles.append(dict(family=r["family"],group=r["group"],challenge=challenge["case"],
            challenge_sha256=challenge["sha256"],training_relative=relative["case"],
            training_sha256=relative["sha256"],arm="",released=0))
    family_ids = {r["group"] for r in decisions}
    withdrawn = [dict(case=r["case"],path=r["path"],sha256=r["sha256"],group=by_path[r["path"]],
                       reason="provisional Study 2 challenge family" if by_path[r["path"]] in family_ids
                       else "potential relative of family 5") for r in prior
                 if by_path[r["path"]] in family_ids | matched_groups]
    assert len(withdrawn)==7
    assert len(roles)==1 and len({r[k] for r in roles for k in ("challenge_sha256","training_sha256")})==2
    assert set(r["sha256"] for r in withdrawn) >= {r[k] for r in roles for k in ("challenge_sha256","training_sha256")}
    save("family_dispositions.csv",decisions)
    save("draft_roles.csv",roles)
    save("study2_exclusion_review.csv",withdrawn)
    print(Counter(r["outcome"] for r in decisions))


if __name__=="__main__":
    main()
