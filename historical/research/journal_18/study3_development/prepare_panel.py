"""Record a role proposal for the historical panel without releasing any training data."""
import hashlib
import json
from collections import Counter

from compare import HERE, G, J, R, S, bad, by_path, excluded, panel, pool, read, save


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    samples = panel()
    proposal = pool()
    assert samples == [
        {**r,"width":int(r["width"]),"height":int(r["height"])}
        for r in read(HERE/"historical_references.csv")
    ]
    assert len(proposal)==1051 and len({r["sha256"] for r in proposal+samples})==1079
    train_groups = {by_path[r["path"]] for r in proposal}
    panel_groups = {r["group"] for r in samples}
    assert not train_groups & panel_groups
    assert not {r["sha256"] for r in samples} & excluded
    assert not panel_groups & bad
    assert not any((set(G[g]) - {g}) & (panel_groups|train_groups|bad) for g in panel_groups)
    pair_rows = read(HERE/"scene_comparisons.csv")
    assert len(pair_rows)==28*244 + 28*27//2 and max(int(r["inliers"]) for r in pair_rows)<6
    assert not read(HERE/"fingerprint_links.csv")
    f = {r["path"]:r for r in read(R/"step2/provisional_groups.csv")}
    train_pixels = {f[r["path"]]["pixel_sha256"] for r in proposal}
    panel_pixels = {f[r["path"]]["pixel_sha256"] for r in samples}
    assert len(panel_pixels)==28 and not train_pixels & panel_pixels
    assert not panel_pixels & {r["pixel_sha256"] for r in f.values() if r["sha256"] in excluded}
    for r in samples:
        r["role"] = "historical development evaluation"
        r["used_to_select_threshold"] = 0
    save("development_panel.csv",samples)
    config = json.loads((J/"design.json").read_bytes())
    assert config["training_enabled"] is False and config["approved_training_manifests"] is None
    assert all(r["status"]=="BLOCKED" for r in read(J/"runs.csv"))
    assert len(read(J/"dispute_hold.csv"))==152
    files = ("development_panel.csv","historical_references.csv","fingerprint_links.csv","scene_comparisons.csv")
    stamp = {p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in files}
    result = dict(purpose="locked descriptive development scoring proposal",training_enabled=False,
        confidence=.25,localization_iou=.50,maximum_detections=100,
        calibration_source=None,panel_counts=Counter(r["target"] for r in samples),sha256=stamp)
    (HERE/"panel_snapshot.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["panel_counts"],"max local feature inliers",max(int(r["inliers"]) for r in pair_rows))


if __name__=="__main__":
    main()
