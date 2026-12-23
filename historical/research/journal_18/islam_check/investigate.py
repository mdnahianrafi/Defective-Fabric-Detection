import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'scene_check'))
from links import *

rows = read(A/'indirect_additions.csv')
assert len(rows) == 53 and len({r['unit'] for r in rows}) == 13
islam = {g for g, source in src.items() if source == 'Islam'}
other_pairs = {r['group'] for r in inv if r['status']=='paired reserve'} - {
    r['group'] for r in read(A/'2_retained_pairs.csv')}
evaluation = {r['group'] for r in dec.values() if r['prior_role']=='evaluation only'}
guards = bad | other_pairs | evaluation
routes = nx.multi_source_dijkstra_path(G, sorted(bad & set(G)), weight=None)
local = nx.multi_source_dijkstra_path(G.subgraph(islam), sorted(islam & bad), weight=None)
earlier = read(S/'reconstruction_821j/pairs.csv')
historical = defaultdict(list)
for r in earlier:
    if int(r['inliers']) >= 6:
        historical[r['group_a']].append(r)
        historical[r['group_b']].append(r)

def save(name, data):
    with (HERE/name).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)

def main():
    from PIL import ImageDraw
    pages = []
    output = []
    samples = sorted(rows, key=lambda r:(r['archive_class'],r['unit'],r['case']))
    for index, r in enumerate(samples):
        g = r['group']
        assert g not in guards and r['sha256'] not in excluded and r['valid_boxes']=='1'
        path = PHOTOS/r['path']
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == r['sha256']
        rects = json.loads(r['xyxy'])
        with Image.open(io.BytesIO(data)) as im:
            assert im.size == (int(r['width']),int(r['height']))
            im = im.convert('RGB')
        for a,b,c,d in rects:
            assert 0<=a<c<=im.width and 0<=b<d<=im.height
            ImageDraw.Draw(im).rectangle([a,b,c,d],outline='#00ffff',width=4)
        im.thumbnail((185,185))
        if index % 30 == 0:
            pages.append(Image.new('RGB',(6*185,5*206),'#112329'))
        x,y = index%6*185,(index%30)//6*206
        pages[-1].paste(im,(x,y+20))
        ImageDraw.Draw(pages[-1]).text((x+3,y+2),r['case']+' '+(r['pair_rank'] or r['older_id']),fill='white')
        route = list(reversed(routes[g]))
        own = list(reversed(local.get(g,[])))
        assert len(route)>=3
        output.append(dict(case=r['case'],unit=r['unit'],group=g,sha256=r['sha256'],path=r['path'],
            archive_class=r['archive_class'],archive_split=r['archive_split'],pair=r['pair_rank'],
            older_case=r['older_id'],previous_confirmation=r['exact_review'],
            hops=len(route)-1,shortest_path=' -> '.join(route),
            sources=' -> '.join(src[k] for k in route),
            islam_path=' -> '.join(own),
            direct_guard=' | '.join(sorted(set(G[g])&guards)),
            prior_feature_matches=json.dumps(historical[g]),approved=0))
    save('trace.csv',output)
    for index,page in enumerate(pages):
        page.save(HERE/f'photos{index+1}.jpg',quality=94)
    print(Counter((r['archive_class'],bool(r['islam_path']),bool(r['direct_guard'])) for r in output))

if __name__=='__main__':
    main()
