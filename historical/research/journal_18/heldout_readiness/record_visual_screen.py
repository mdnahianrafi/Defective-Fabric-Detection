from collections import Counter
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
holes = set("0206 0210 0215 0222 0224 0230 0235 0239 0247 0252".split())
stains = set(("0724 0732 0733 0735 0736 0737 0738 0784 0717 0719 0720 0722 0723 0725 0726 0728 "
              "0730 0731 0741 0747 0755 0756 0762 0763 0768 0769 0773 0774 0777 0780 0781 0783 0788 0795").split())
selected = {"hole": holes, "visible_stain": stains}
with (HERE / "bdfd9_candidates.csv").open(encoding="utf8", newline="") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    key = Path(row["image"]).stem[-4:]
    category = row["candidate_class"]
    if key in selected.get(category, set()):
        row["visual_status"] = "conservative positive shortlist"
        row["review_note"] = "Candidate label visible in crop and full frame. Independence and annotation completeness unresolved."
    elif category == "clean":
        row["visual_status"] = "hold from clean"
        row["review_note"] = {"0051":"Unexplained horizontal line or crease.", "1011":"Bright opening-like feature."}[key]
    elif key in {"0420","0434"}:
        row["visual_status"] = "hold from hole shortlist"
        row["review_note"] = "Long knit run extends beyond the box in the full frame."
    else:
        row["visual_status"] = "outside conservative shortlist"
        row["review_note"] = "Crop triaged. Full-frame adjudication pending."
    assert row["admitted"] == "no"
assert len(rows) == 209
picked = [r for r in rows if r["visual_status"] == "conservative positive shortlist"]
assert Counter(r["candidate_class"] for r in picked) == {"hole":10,"visible_stain":34}
with (HERE / "bdfd9_visual_screen.csv").open("w", encoding="utf8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(Counter((r["candidate_class"],r["factory"]) for r in picked))
print("Primary admissions:", sum(r["admitted"]=="yes" for r in rows))
