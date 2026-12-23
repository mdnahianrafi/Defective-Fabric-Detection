"""Review thumbnails in original image-number order. No training or prediction."""
import json
from pathlib import Path
from PIL import Image,ImageDraw

out = Path(__file__).parent
data = json.loads((out/'initial_positive_only/assignments.json').read_bytes())
held = json.loads((out/'initial_positive_only/similarity_holds.json').read_bytes())
files = {r['path']:k for k in ('shared','validation','score_A','score_B') for r in data[k]}
for a,b in held.values():
    files[a] = 'held'
    files.setdefault(b,'neighbor')
sheet = Image.new('RGB',(10*150,((len(files)+9)//10)*166),'white')
draw = ImageDraw.Draw(sheet)
for i,p in enumerate(sorted(files)):
    x,y = 150*(i%10),166*(i//10)
    with Image.open(Path('Dataset Images/Dataset_for_Model')/p) as im:
        sheet.paste(im.resize((148,148)),(x,y))
    draw.text((x,y+148),Path(p).name[:8]+' '+files[p],fill='black')
sheet.save(out/'review.jpg',quality=90)
