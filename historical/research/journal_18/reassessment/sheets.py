from pathlib import Path
from collections import Counter
import csv, json, math
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
P=D/'sheets'
P.mkdir(exist_ok=True)
images=D.parents[2]/'Dataset Images/Dataset_for_Model'
with (D/'screen.csv').open() as f: rows=list(csv.DictReader(f))
out=[]
def sheet(title,examples,ncols,per_page,w,h,native=False):
    for i in range(0,len(examples),per_page):
        block=examples[i:i+per_page]
        page=Image.new('RGB',(w*ncols,math.ceil(len(block)/ncols)*(h+20)),'#14202a')
        draw=ImageDraw.Draw(page)
        for pos,r in enumerate(block):
            x=pos%ncols*w
            y=pos//ncols*(h+20)
            with Image.open(images/r['path']) as origin:
                im=origin.convert('RGB')
            boxes=json.loads(r['xyxy'])
            if native and boxes:
                a,b,c,d=boxes[0]
                cx=(a+c)/2;cy=(b+d)/2
                size=min(im.width,max(int(max(c-a,d-b)*1.35),w))
                l=max(0,min(im.width-size,int(cx-size/2)))
                t=max(0,min(im.height-size,int(cy-size/2)))
                im=im.crop((l,t,l+size,t+size))
            elif boxes:
                for box in boxes:ImageDraw.Draw(im).rectangle(box,outline='#00dddd',width=3)
            im.thumbnail((w-2,h-1))
            page.paste(im,(x+(w-im.width)//2,y+18+(h-im.height)//2))
            head=r['case']+' '+(r.get('pair_rank') or r.get('older_id') or r.get('B_id') or Path(r['path']).stem[:7])
            draw.text((x+4,y+2),head,fill='white',font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14))
            out.append(dict(sheet=title+str(i//per_page)+'.jpg',row=pos//ncols+1,column=pos%ncols+1,case=r['case']))
        page.save(P/(title+str(i//per_page)+'.jpg'),quality=94)
def ordered(code):
    return sorted([r for r in rows if r['pool']==code],key=lambda r:(int(r['pair_rank'] or 0),r['group'],r['case']))
if __name__=='__main__':
    sheet('pair',ordered('2_retained_pairs'),8,64,168,164,True)
    sheet('conflict',ordered('1_conflict'),8,64,167,165)
    sheet('pilot',ordered('3_pilot'),8,64,165,164)
    sheet('exposure',ordered('3_exposure'),8,72,154,154)
    sheet('texture',sorted(ordered('4_pathirana'),key=lambda r:int(Path(r['path']).stem)),5,25,262,300)
    with (P/'index.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0])
        writer.writeheader();writer.writerows(out)
    print(Counter(r['sheet'] for r in out))

