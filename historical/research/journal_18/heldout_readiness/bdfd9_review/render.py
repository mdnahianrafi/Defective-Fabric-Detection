from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import io,zipfile,csv,math
out=Path('research/journal_18/heldout_readiness/bdfd9_review')
rows=list(csv.DictReader((out.parent/'bdfd9_candidates.csv').open(encoding='utf8')))
with zipfile.ZipFile('research/step8/acquisition_e/staging/BDFD9_v3.zip') as z:
 for kind, cls in [('hole',1),('visible_stain',4),('clean',None)]:
  pool=sorted((r for r in rows if r['candidate_class']==kind),key=lambda r:(r['source_split']!='test',r['image']))
  for offset in range(0,len(pool),30):
   page=pool[offset:offset+30]
   canvas=Image.new('RGB',(1200,math.ceil(len(page)/6)*160),'#eeeeee'); draw=ImageDraw.Draw(canvas)
   for i,r in enumerate(page):
    name=r['image']; head=f"BDFD9_v3/{r['source_split']}"
    im=Image.open(io.BytesIO(z.read(f'{head}/images/{name}'))).convert('RGB')
    all_boxes=[tuple(map(float,l.split())) for l in z.read(f'{head}/labels/{Path(name).stem}.txt').decode().splitlines()]
    w,h=im.size
    def coords(b):
     _,x,y,bw,bh=b
     return ((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h)
    target=[coords(b) for b in all_boxes if b[0]==cls]
    area=(0,0,w,h)
    if target:
     left,top,right,bottom=(min(b[0] for b in target),min(b[1] for b in target),max(b[2] for b in target),max(b[3] for b in target))
     pad=max((right-left)*.36,(bottom-top)*.36,min(w,h)*.07)
     area=(max(0,int(left-pad)),max(0,int(top-pad)),min(w,math.ceil(right+pad)),min(h,math.ceil(bottom+pad)))
    view=im.crop(area); thumb=ImageOps.contain(view,(196,134)); x=i%6*200+2; y=i//6*160
    canvas.paste(thumb,(x,y)); sx=thumb.width/view.width; sy=thumb.height/view.height
    for b in target:
     a,c,d,e=b
     draw.rectangle((x+(a-area[0])*sx,y+(c-area[1])*sy,x+(d-area[0])*sx,y+(e-area[1])*sy),outline='#ff9900',width=1)
    draw.text((x,y+136),f"{Path(name).stem[-4:]} {r['factory']} {r['source_split']}",fill='black')
   canvas.save(out/f'{kind}_{offset//30+1}.jpg',quality=90)
