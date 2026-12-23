"""Stain-only development diagnostics on saved native-coordinate predictions."""
import math,json

def overlap(box,ref):
    x,y,u,v=box[:4]
    a,b,c,d=ref
    area=max(0,min(u,c)-max(x,a))*max(0,min(v,d)-max(y,b))
    return area/((u-x)*(v-y)+(c-a)*(d-b)-area)

def assess(preds,records):
    val={r['case']:r for r in records if r['split']=='val'}
    assert set(preds)==set(val) and len(val)==7
    out={}
    for k,boxes in preds.items():
        r=val[k]
        w,h=int(r['width']),int(r['height'])
        refs=json.loads(r['xyxy'])
        free=set(range(len(refs)))
        candidates=[]
        rejected=[]
        for rank,box in enumerate(boxes,1):
            x,y,u,v,s,c=box
            assert all(map(math.isfinite,box)) and c==0 and 0<=s<=1
            if not (0<=x<u<=w and 0<=y<v<=h):
                rejected.append(rank)
                continue
            candidates.append((rank,box))
        hits=[]
        for rank,b in sorted(candidates,key=lambda t:-t[1][4]):
            if free:
                j=max(sorted(free),key=lambda j:overlap(b,refs[j]))
                if overlap(b,refs[j])>=0.5:
                    hits.append([rank,j+1,b[4],overlap(b,refs[j])])
                    free.remove(j)
        out[k]=dict(saved=len(boxes),cap_reached=len(boxes)>=100,invalid_ranks=rejected,
                    valid=len(candidates),references=len(refs),hits=hits,misses=len(free),
                    max_iou=max((overlap(b,t) for _,b in candidates for t in refs),default=None),
                    alarm_025=any(b[4]>=.25 for _,b in candidates))
    return dict(cases=out,invalid=sum(len(x['invalid_ranks']) for x in out.values()),
                saturated=sum(x['cap_reached'] for x in out.values()),
                hits_floor=sum(len(x['hits']) for x in out.values()),
                hits_025=sum(h[2]>=.25 for x in out.values() for h in x['hits']),
                negative_alarms_025=sum(x['alarm_025'] for x in out.values() if not x['references']))
