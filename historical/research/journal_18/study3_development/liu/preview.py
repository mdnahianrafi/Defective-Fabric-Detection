"""Generate review sheets in hash-ranked order, without detector results."""
from pathlib import Path
import csv

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parents[1]
ROOT = JOURNAL.parents[1]/"Dataset Images/Dataset_for_Model"


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def sheets(records, series, size):
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",18)
    for pos in range(0,len(records),8):
        width,height = size
        current = records[pos:pos+8]
        canvas = Image.new("RGB",(4*width,((len(current)+3)//4)*(height+26)),"#213234")
        draw = ImageDraw.Draw(canvas)
        for k,r in enumerate(current):
            x,y = k%4*width,k//4*(height+26)
            with Image.open(ROOT/r["path"]) as img:
                img.thumbnail(size)
                canvas.paste(img,(x+(width-img.width)//2,y+26))
            name = f"{r.get('rank',r.get('case'))} · {Path(r['path']).name}"
            draw.text((x+6,y+3),name,font=font,fill="white")
        canvas.save(HERE/f"{series}_{pos//8+1}.jpg",quality=95)


if __name__=="__main__":
    queue = read(JOURNAL/"lattice_queue.csv")
    sheets(queue[:24],"candidate",(420,570))
    existing = [r for r in read(JOURNAL/"candidate_review.csv") if r["source"]=="Liu"]
    sheets(existing,"existing",(320,435))
