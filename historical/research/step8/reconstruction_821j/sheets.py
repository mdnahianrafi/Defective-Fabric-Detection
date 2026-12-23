from inventory import *
from PIL import ImageDraw
I=g.read('reconstruction_821j/inventory.csv')
by={r['path']:r for r in I}
cands={r['group']:r['case'] for r in g.read('recovery/candidates.csv')}
orig={r['group']:r for r in pool}
def sheet(pairs,name,n=6,w=190):
 im=Image.new('RGB',(n*w,((len(pairs)+n-1)//n)*(w+20)),'white')
 for i,(k,r) in enumerate(pairs):
    assert r['group'] not in g.blocked
    thumb=Image.open(g.base/r['path']).convert('RGB')
    draw=ImageDraw.Draw(thumb)
    for _,x,y,u,v in json.loads(r['archive_boxes']):draw.rectangle((x,y,u,v),outline='red',width=3)
    thumb.thumbnail((w,w))
    x=i%n*w;y=i//n*(w+20)
    im.paste(thumb,(x,y))
    ImageDraw.Draw(im).text((x,y+w),k,fill='black')
 im.save(D/(name+'.jpg'),quality=92)
if __name__=='__main__':
 b=[];p=[]
 for r in I:
    k=r['group']
    if cache[k]&(g.blocked|val) or r['prior_pilot']=='validation':continue
    if r['source']=='Pathirana' and k not in known:
        p.append((Path(r['path']).stem+' '+r['prior_hold'][:8],r))
    if r['source']=='Islam' and r['mapped_hints'] and (k not in known or k in train):
        b.append((orig[k]['case'] if k in train else cands.get(k,'?'),r))
 sheet(p,'path',6,173)
 sheet(b,'islam',9,134)

