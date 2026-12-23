from screen import *
from PIL import ImageDraw
from functools import lru_cache
def key(g):return (data[groups[g][0]].get('target',''),stem(data[groups[g][0]]))
left=sorted({x[0] for x in pairs},key=key)
right=sorted({x[1] for x in pairs},key=key)
ids={g:'T%03d'%i for i,g in enumerate(left,1)}|{g:'R%03d'%i for i,g in enumerate(right,1)}
@lru_cache(None)
def tile(k):
    with Image.open(PHOTOS/data[k]['path']) as im:
        return ImageOps.contain(im.convert('RGB'),(110,110))
def gallery(labels,name,cols=9):
    sheet=Image.new('RGB',(112*cols,131*((len(labels)+cols-1)//cols)),'#142430')
    draw=ImageDraw.Draw(sheet)
    for i,(k,label) in enumerate(labels):
        x,y=i%cols*112,i//cols*131
        sheet.paste(tile(k),(x,y))
        draw.text((x,y+110),label,fill='white')
    sheet.save(HERE/(name+'.jpg'),quality=90)
def pick(g):
    return min(groups[g],key=lambda k:('_augmented' in data[k]['path'],len(data[k]['path'])))
def short(k):
    return re.sub('_(jpg|png|jpeg)$','',stem(data[k])).replace('IMG_','').replace('20240424_','').replace('20240508_','M').replace('20240510_','N')[-9:]
if __name__=='__main__':
    gallery([(pick(g),ids[g]+' '+short(pick(g))) for g in right],'guards',10)
    for j in range(2):
        gallery([(pick(g),ids[g]+' '+short(pick(g))) for g in left[64*j:64*(j+1)]],'train%d'%j,8)
    save('groups.csv',[dict(code=ids[g],group=g,kind=data[pick(g)]['source'],files=len(groups[g]),sample=pick(g),stem=stem(data[pick(g)]),links=' '.join(ids[h] for h in right if (g,h) in pairs)) for g in left+right])
