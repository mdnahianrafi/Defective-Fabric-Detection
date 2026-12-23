"""Render the nine first-review pairs and check their rotated fingerprints."""
from check import A, HERE, JOURNAL, PHOTOS, R, S, bad, inv, read, save
import json
import sys
from collections import defaultdict

from PIL import Image, ImageDraw

sys.path.insert(0, str(S))
from similarity import orientations


def main():
    families = read(HERE / "islam_families.csv")
    first = [r for r in families if r["queue"] == "first family review"]
    retained = {r["case"]:r for r in read(A/"2_retained_pairs.csv")}
    other_reserved = {r["group"] for r in inv if r["status"]=="paired reserve"} - {
        r["group"] for r in families}
    challenge_groups = {r["group"] for r in families}
    refs = defaultdict(list)
    for r in inv:
        if r["group"] in bad | other_reserved | challenge_groups:
            refs[r["group"]].append(r["path"])
    features = {r["path"]:int(r["phash"],16) for r in
                map(json.loads,(R/"step2/image_features.jsonl").read_text().splitlines())}
    pages = []
    metrics = []
    for index, family in enumerate(first):
        if index % 3 == 0:
            pages.append(Image.new("RGB",(880,3*218),"#172427"))
        page = pages[-1]
        y = index % 3 * 218
        for col, key in enumerate(("view_a","view_b")):
            r = retained[family[key]]
            sigs = orientations(PHOTOS/r["path"])
            assert sigs[0] == features[r["path"]]
            for kind, groups in (("guarded",bad|other_reserved),
                                 ("other challenge",challenge_groups-{family["group"]})):
                distance, ref = min((min((s^features[p]).bit_count() for s in sigs),p)
                                    for g in groups for p in refs[g])
                metrics.append(dict(family=family["family"],case=r["case"],pool=kind,
                                    distance=distance,neighbor=ref))
            with Image.open(PHOTOS/r["path"]) as source:
                image = source.convert("RGB")
            left,top,right,bottom = json.loads(r["xyxy"])[0]
            crop = image.crop((max(0,int(left)-24),max(0,int(top)-24),
                               min(image.width,int(right)+25),min(image.height,int(bottom)+25)))
            ImageDraw.Draw(image).rectangle((left,top,right,bottom),outline="#32ffff",width=4)
            x = col * 440
            ImageDraw.Draw(page).text((x+4,y+3),f'Family {family["family"]} · {r["case"]}',fill="white")
            image.thumbnail((195,195))
            crop.thumbnail((236,195))
            page.paste(image,(x,y+20))
            page.paste(crop,(x+201,y+20))
    for number,page in enumerate(pages,1):
        page.save(HERE/f"pair_review_{number}.jpg",quality=94)
    save("first_family_fingerprints.csv",metrics)
    print([(r["family"],r["case"],r["pool"],r["distance"]) for r in metrics if r["distance"]<=12])


if __name__ == "__main__":
    main()
