"""Manual image triage. Rectangles are review suggestions, excluded from target tables."""
from pathlib import Path
from collections import Counter
import csv,json
D=Path(__file__).resolve().parent
S=D.parents[1]/'step8'
# Visual coordinates on texture sheets, relative to each photograph. No model output.
corners={
18:[[19,27,72,80],[212,53,260,130],[135,136,196,195]],
20:[[15,0,52,53],[113,0,190,51],[0,111,90,171],[114,111,215,172]],
21:[[0,0,75,35],[16,116,107,177],[208,87,260,138]],
23:[[132,11,226,86]],
24:[[111,0,211,85]],
26:[[0,83,88,155],[145,70,260,145]],
28:[[79,65,185,130]],
31:[[65,0,118,24],[39,132,109,240]],
32:[[11,112,93,241]],
51:[[55,117,173,218]],
66:[[96,163,133,195]],
67:[[120,148,152,195]],
78:[[0,46,10,65],[81,0,107,15],[117,0,139,24],[58,51,160,100],[217,62,260,158],[52,169,105,195]],
80:[[48,0,85,17],[117,11,207,54],[67,113,153,157],[220,119,260,181]],
83:[[84,74,169,127]],
84:[[16,146,87,195],[174,159,244,195]],
103:[[0,87,71,133],[38,133,104,177]],
111:[[205,88,260,126]],
112:[[108,0,184,36],[119,117,211,238]],
113:[[125,8,172,55],[0,46,22,85]],
145:[[152,76,224,147]],
148:[[145,0,224,55]],
166:[[186,145,260,195]],
168:[[130,111,260,195]],
169:[[0,116,92,195]],
176:[[139,0,203,34],[0,53,34,83],[207,82,257,115],[46,149,119,188]],
178:[[0,90,22,133],[114,78,229,149]],
186:[[61,78,80,95],[209,105,224,127],[27,195,60,231]],
191:[[183,0,260,78]],
193:[[0,0,32,54],[90,101,202,203],[201,127,224,174]],
197:[[48,42,120,150],[217,97,260,195]],
198:[[0,71,55,125],[127,88,200,147]],
201:[[22,83,124,149],[184,25,207,49]],
206:[[3,13,15,26],[21,26,34,41],[114,9,128,21],[176,56,186,68],[218,119,232,135],[118,167,131,181],[193,174,205,189]],
207:[[182,146,260,195]],
212:[[69,124,126,190],[136,94,157,114],[12,227,34,250],[72,262,84,280]],
213:[[7,76,34,110],[103,213,138,245]],

225:[[108,146,159,212]],
242:[[56,0,126,30]],
250:[[175,139,245,195]],
269:[[145,0,260,57]],
275:[[128,0,260,110]],
284:[[0,70,62,146],[131,66,246,159]],
289:[[33,62,124,175],[238,118,260,160]],
291:[[25,57,113,164],[218,111,254,166]],
293:[[54,68,165,128],[78,113,138,176],[78,255,145,299]],
304:[[148,0,192,25],[0,0,52,38],[2,62,45,97],[0,136,30,179],[2,222,59,299],[182,148,224,210],[197,206,224,234]],
310:[[82,23,107,59],[138,167,157,184],[102,183,178,242],[204,27,224,50]],
322:[[177,57,200,82]],
329:[[52,111,80,135],[207,108,235,141]],
330:[[103,68,154,110],[209,64,245,97]],
331:[[48,77,68,101],[144,73,175,106]],
335:[[99,12,172,181]],
349:[[9,96,98,174]],
371:[[70,77,92,105]],
373:[[141,158,164,189]],
}
# Suspected comparisons, not adjudications of shared garment identity.
clusters=[[20,21,24,26,28,29],[31,32],[66,67],[78,80],[166,168,169,172,173],
          [193,195],[197,198],[206,207],[212,213],[219,220],[269,271],
          [289,291],[302,304,310,312],[329,330,331],[371,373]]
families={k:'/'.join(map(str,c)) for c in clusters for k in c}
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
screen=read(D/'decisions.csv')
rows={int(Path(r['source_file']).stem):r for r in screen if r['pool']=='4_pathirana'}
assert len(rows)==104 and set(corners)<=rows.keys() and set(families)<=rows.keys()
draft={r['sha256']:r for r in read(S/'experiment_b_split/pathirana_draft_boxes.csv')}
assert len(set(draft)&{r['sha256'] for r in rows.values()})==5
# Apply scene holds to the entire suspected family, including new link checks.
liu_guard={r['group'] for r in read(S/'negatives_821l/liu_controls.csv')}
liu_guard.update(r['group'] for r in read(S/'experiment_b_split/liu_native_review.csv')
                 if r['pool']=='Liu clean test candidate')
liu_near=set()
for e in read(S/'scale_820/similarity.csv')+read(D/'pair_similarity.csv'):
    a,b=e['left'],e['right']
    if a in liu_guard:liu_near.add(b)
    if b in liu_guard:liu_near.add(a)
def scene_hold(i,r):
    if r['group_flags']:return r['group_flags']
    if 'pilot' in r['direct'] or 'old pair' in r['direct']:return 'historical link check'
    if i in (168,172,289,291):return 'earlier scene hold'
    if r['group'] in liu_near:return 'Liu hold similarity check'
    return ''
holds={i:scene_hold(i,r) for i,r in rows.items()}
for cluster in clusters:
    if any(holds[i] for i in cluster):
        for i in cluster:
            holds[i]=holds[i] or 'possible relative of flagged photo'
work=[]
for i,r in sorted(rows.items()):
    w,h=int(r['width']),int(r['height'])
    assert sorted([w,h])==[1488,1984]
    sw,sh=(260,195) if w>h else (224,299)
    boxes=[]
    source='none'
    if i in corners:
        boxes=[[round(x*w/sw),round(y*h/sh),round(u*w/sw),round(v*h/sh)] for x,y,u,v in corners[i]]
        source='assistant visual draft'
    if r['sha256'] in draft:
        assert not boxes
        boxes=json.loads(draft[r['sha256']]['xyxy'])
        source='prior draft '+r['B_id']
    assert all(0<=x<u<=w and 0<=y<v<=h for x,y,u,v in boxes)
    flags=holds[i]
    if flags:task='scene hold'
    elif boxes:task='review draft'
    else:task='whole photo judgment'
    note='Inspect all edges and small marks before confirming. Drafts may miss instances.'
    if not boxes:note='Faint, obscured or unclear at preview scale. Never infer clean from a missing box.'
    if r['sha256'] in draft:note=draft[r['sha256']]['notes']
    if i in (168,172,289,291):note+=' Keep earlier paired-view hold until scene review.'
    work.append(dict(case=r['case'],path=r['path'],sha256=r['sha256'],width=w,height=h,
                     group=r['group'],history=r['B_id'],compare=families.get(i,''),links=r['direct'],
                     hold=flags,task=task,evidence=source,xyxy=json.dumps(boxes),note=note,admitted=0))
with (D/'pathirana_review.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(work[0]))
    writer.writeheader();writer.writerows(work)
print(Counter(r['task'] for r in work),Counter(r['evidence'][:9] for r in work))
print(len(corners),sum(map(len,corners.values())),sum(len(json.loads(r['xyxy'])) for r in work))
if __name__=='__main__':
    from sheets import sheet
    sheet('draft',[r for r in work if r['xyxy']!='[]'],6,36,220,230)
