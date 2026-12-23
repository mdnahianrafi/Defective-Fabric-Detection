from follow import *
from PIL import ImageDraw
from itertools import batched
import zipfile

priority=read(HERE/'priority.csv')
cases_in_review={r['case']:r for r in read(HERE/'photo_decisions.csv') if r['decision']=='unresolved'}
assert len(priority)==95 and len(cases_in_review)==275
index={code:group for group,code in ids.items()}
index.update({k:r['group'] for k,r in guards.items()})
records=defaultdict(list)
with zipfile.ZipFile(HERE.parent/'inputs.zip') as z:
    m=json.loads(z.read('manifest.json'))
    for r in m['items']:
        if r['case'] in cases_in_review:
            assert hashlib.sha256(z.read(r['file'])).hexdigest()==r['sha256']
for table in ['geometry','crosscheck','adjacent_geometry','remaining_geometry']:
    for r in read(HERE/(table+'.csv')):
        if r['case'] in cases_in_review:
            records[cases_in_review[r['case']]['code']].append(r)

comparisons=[
('T083 T085','R064 R066 R067 R068'),
('T100 T101 T102','R038'),('T068 T069 T070','R049'),
('T004 T005 T006 T007 T008 T009 T010 T011 T012 U003 U045 U046 U047 U048 U049 U050','R015'),
('T002 T022 T023 U053 U055 U056','R044 R045 R046'),
('U009 U062 U063','R059'),('U026 U027','G1682'),('U031 U036 U037 U038 U041','R053 R054 R055 R056 R057'),
('U065 U066 U067 U068 U069','R060 R061'),
('T037 T038 T039 T040 T041 T042 T043 U070 U071 U072','R005 R006'),
('T044 T045 U073','R007 R008'),('T049 U076 U122','R009 R010'),
('T055 T056','R011'),('T060 T061 U002 U081 U082 U083 U084 U085 U086 U123 U124','R012'),
('T062 T063 T064 T065 T066 T123 U087 U088 U089 U091 U125','R013 R014 G0333'),
('T081','R041'),('T089 T090 T091 T092 T096 U103 U104','R058'),('T122','R004'),('T124','R002')]
manual={i: [pick(index[x]) if x in ids.values() else x for x in refs.split()] for targets,refs in comparisons for i in targets.split()}
assert set(manual)=={r['code'] for r in priority}

def description(k):
    return ids.get(data[k]['group'],k)+' '+short(k)

if __name__=='__main__':
    boxes={r['case']:json.loads(r['boxes']) for r in audit}
    order=sorted(priority,key=lambda r:(-int(r['files']),data[pick(r['group'])]['target']!='broken_button',r['code']))
    for page,chunk in enumerate(batched(order,8),1):
        sheet=Image.new('RGB',(1000,144*len(chunk)),'#17252e')
        draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(chunk):
            code=r['code']
            candidate=pick(r['group'])
            options=sorted(records[code],key=lambda x:(int(x['inliers']),float(x['corr'])),reverse=True)
            refs=manual[code]
            best=next((q['guard'] for q in options if q['guard'] not in refs), None)
            cards=[candidate]+refs+([best] if best else [])
            for i,k in enumerate(cards):
                with Image.open(PHOTOS/data[k]['path']) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB')
                if k==candidate:
                    for b in boxes[k]:
                        ImageDraw.Draw(im).rectangle(b,outline='cyan',width=3)
                im.thumbnail((136,119))
                x,y=i*142,j*144
                sheet.paste(im,(x,y))
                draw.text((x,y+120), description(k),fill='white' if i==0 else 'orange')
            draw.text((0,j*144+131),f"{r['files']} files | {data[candidate]['target']}",fill='white')
        sheet.save(HERE/f'revisit_{page:02}.jpg',quality=91)
    print(f'Generated {page} sheets for {len(priority)} groups')

