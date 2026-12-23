"""Compare available Islam development views without opening guarded images."""
import re
from collections import defaultdict

from PIL import Image, ImageDraw

from check import A, G, HERE, PHOTOS, bad, by_path, excluded, inv, read, save


def serial(path):
    match = re.search(r"IMG_(d{4})(?:_|.|j)", path.rsplit("/", 1)[-1], re.I)
    return int(match[1]) if match else None


def main():
    families = read(HERE / "islam_families.csv")
    roster = {r["case"]:r for r in read(A/"2_retained_pairs.csv")}
    images = defaultdict(list)
    for r in inv:
        if r["source"] == "Islam":
            images[r["group"]].append(r)
    output = []
    tiles = []
    for f in families:
        if f["queue"] == "prior hold":
            continue
        g = f["group"]
        view = roster[f["view_a"]]
        number = serial(view["path"])
        nearby = set()
        if number is not None:
            nearby = {k for k,rows in images.items() if any(
                (s:=serial(r["path"])) is not None and abs(s-number)<=2 for r in rows)}
        groups = (set(G[g]) & images.keys()) | nearby | {g}
        for h in sorted(groups,key=lambda h:(h!=g,h)):
            refs = sorted(images[h],key=lambda r:r["path"])
            guarded = h in bad or any(r["sha256"] in excluded for r in refs)
            if h == g:
                refs = [roster[f["view_a"]],roster[f["view_b"]]]
            selected = refs if h == g else refs[:1]
            for r in selected:
                output.append(dict(family=f["family"],other_group=h,path=r["path"],
                    relation="pair" if h==g else "hash or unit link" if h in G[g] else "nearby filename",
                    opened=int(not guarded)))
                tiles.append((f["family"],r["path"],guarded,h==g))
    save("comparison_sources.csv",output)
    for k in range(0,len(tiles),30):
        subset = tiles[k:k+30]
        page = Image.new("RGB",(1020,((len(subset)+5)//6)*178),"#172427")
        draw = ImageDraw.Draw(page)
        for i,(family,path,guarded,query) in enumerate(subset):
            x,y = i%6*170,i//6*178
            name = path.rsplit("/",1)[-1].split(".rf.")[0]
            draw.text((x+2,y+1),f"{family}{'*' if query else ''} {name[:19]}",fill="white")
            if guarded:
                draw.text((x+8,y+40),"Guarded",fill="white")
                continue
            with Image.open(PHOTOS/path) as photo:
                photo.thumbnail((165,155))
                page.paste(photo,(x+2,y+20))
        page.save(HERE/f"neighbors_{k//30+1}.jpg",quality=92)
    print(len(tiles),"comparisons,",sum(t[2] for t in tiles),"guarded entries")


if __name__ == "__main__":
    main()
