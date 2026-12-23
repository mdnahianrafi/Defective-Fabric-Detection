"""Evidence dispositions by recorded family. T/U codes refer to group codes, never case IDs."""
from review import *
import zipfile
extra=read(HERE/'adjacent.csv')
ids.update({r['group']:r['code'] for r in extra})
reasons={}
def mark(numbers,decision,reason,prefix='T'):
    for span in numbers.split():
        lo,hi=int(span.split('-')[0]),int(span.split('-')[-1])
        for i in range(lo,hi+1):
            code=f'{prefix}{i:03}'
            assert code not in reasons
            reasons[code]=(decision,reason)
keep='retain provisionally'
hold='unresolved'
strong='scene risk'
mark('1',keep,'Pathirana plain cloth vs Islam spot R009. Smooth brightness gradient explains correlation. No shared structure.')
mark('2 22 23',hold,'Button series around R044 to R046. Similar placket and closely timed captures prevent garment separation.')
mark('3',strong,'Patterned placket and dark button align visually with G1682, IMG_8015 vs IMG_8018.')
mark('4-12',hold,'Same two-hole button and placket series as R015. Different crops cannot establish garment separation.')
mark('13-14',keep,'Narrow repeated stripes with four-hole button and edge layout distinct from the wide stripe R065 and cross stitching G2555.')
mark('15-17',keep,'Dense fine checks differ from the plain button band of R044 and the broad checks of R047 and R048. No aligned landmarks.')
mark('18-21',strong,'Close timestamp and local feature evidence in the R044 to R046 placket series.')
mark('24-28',strong,'Gingham placket and adjacent capture times around R047 and R048. Include later view T028 despite weaker geometry.')
mark('29-32',keep,'Fine dotted or plain bands and pale button geometry differ from guarded check, honeycomb and broken-button scenes.')
mark('33-34',strong,'Distinctive wide windowpane and textured checks with dark button in IMG_8591 to 8600 around R059.')
mark('35-36',strong,'Broad stripe spacing and cross-stitched button match R065. T036 shares the IMG_9887 stem prefix.')
mark('37-43',hold,'Close capture series and similar coarse weave around R005 and R006. Local spot positions differ, specimen identity unknown.')
mark('44-45',hold,'R007 and R008 are seconds away in the creased spot series.')
mark('46',keep,'Dense regular grid and folded ridge differ from the crumpled surfaces in R007 and R008 and the button and seam links.')
mark('47-48 50-54',keep,'Rough mottled or brushed fibers differ from the regular fine ribbing in R009 and R010. No matching spot constellation.')
mark('49',hold,'Similar isolated mark and close acquisition near R009. Smooth intensity match alone cannot resolve.')
mark('55-56',hold,'Spot cluster and capture proximity to R011 and T057 to T059 merit a joint hold.')
mark('57-59',strong,'Local alignments to R011 within the same short spot series.')
mark('60-61',hold,'Brushed dark-mark series close to R012. Limited landmarks to rule out the same specimen.')
mark('62-63 123',hold,'Adjacent sequence and small marks on knit fabric near R013 and R014. Distinct crops alone insufficient.')
mark('64-66',hold,'Ribbed fabric and marks within a minute of G0333 or R013 and R014.')
mark('67',keep,'Short local yarn marks and fine grain. No common layout with guarded marks or button panels.')
mark('68-70',hold,'Adjacent 6196 and 6197 weave views near the 6198 series. No physical separation evidence.')
mark('71-72',strong,'Shared 6198 numeric prefix with R049 and related woven panel. Treat as possible crops.')
mark('73',keep,'Coarse diagonal weave and edge shading differ from regular ribbed, dotted and seam references.')
mark('74-75',keep,'Isolated dense blot with frayed tip on regular mesh differs from the crease and two elongated marks of G2382. Keep same-side variants together.')
mark('76',strong,'IMG_98361 and G2382 IMG_98362 share stem prefix, folds and thin marks.')
mark('77-78',keep,'Gathered waistband or edge seam. No matching button, checked shirt or guarded seam construction.')
mark('79',keep,'Distinct horizontal rows of alternating rectangles. No corresponding guarded defect layout.')
mark('80',strong,'IMG_0301 and R039 IMG_0302 show closely spaced light and dark yarn details on the same knit pattern.')
mark('81',hold,'Only two seconds from R041 on similarly shaded fabric. Sparse texture prevents separation.')
mark('82',keep,'Heavy wrinkled seam with dark material streak differs from R039, patterned check and button references.')
mark('83 85',hold,'Adjacent gingham sequence near R064 or R066 to R068. Physical source unresolved.')
mark('84',strong,'R068 repeats the short horizontal yarn line and adjacent dark band on an elongated check. Both geometry passes flag this pair.')
mark('86-88',keep,'Grid or fine stripe structure and small tears differ from guarded button and spot views. No shared garment landmarks.')
mark('89-92',hold,'Similar frayed openings on wrinkled fabric close to IMG_8502 R058. Identity uncertain.')
mark('93-95',keep,'Pinhole on a narrow raised fold differs from the multiple frayed openings on R058. Retain linked views together.')
mark('96',hold,'Undated hole crop lacks provenance. Generic opening with no seam landmarks for separation from R058.')
mark('97-98',keep,'Closer review shows fine streaked cloth, a seam edge or diagonal stitched panel and an isolated opening. Different construction from the coarse multihole R058 scene. No matching geometry or naming link.')
mark('99',strong,'The rectangular protruding stitch loop repeats at the vertical seam of R038, with adjacent image numbers.')
mark('100-102',hold,'IMG_0231 to 0233 share seam construction and weave near R038 IMG_0226. A different broken stitch could be on the same item.')
mark('103',keep,'Small regular check along a stitched edge differs from large gingham and plain guarded seams.')
mark('104-109 111-118 120',keep,'Distinct ribbed cuff, overlock, edge or seam construction. No corresponding distinctive seam detail in guarded links.')
mark('110',keep,'Curved double fabric edge and open stitch differ from smooth spot references. Correlation follows shading.')
mark('119',strong,'Seam junction and double stitching aligned to R062 in consecutive IMG_9688 and 9689.')
mark('121 125',keep,'Cross-source links to coarse spot or hole photos. No shared surface geometry.')
mark('122',hold,'Stain 187 and reserved 185 have related dark marks and neighboring filenames. No reliable specimen provenance.')
mark('124',hold,'Strong illumination similarity to R002 with too little surface detail for confident separation.')
def extra_hold(numbers,status,why):
    mark(numbers,status,why,'U')
extra_hold('3 45-50',hold,'Additional R015 placket sequence around T004 through T012.')
extra_hold('6 54',strong,'Aligned placket or button details with R045 or R046.')
extra_hold('9 62-63',hold,'Wide windowpane and button series around R059.')
extra_hold('10',strong,'Same stripe and cross stitching as R065.')
extra_hold('11-12 39',strong,'R050 to R052 garment edge, patterned background and linked recorded unit.')
extra_hold('13-22 34-35',strong,'Local alignments to G1573, G1583 or G1605 or a recorded same-unit relation in the plaid series.')
extra_hold('26-27',hold,'Motif and numeric sequence around G1682.')
extra_hold('30',strong,'Button, placket and weave geometry near R054.')
extra_hold('31 36-38 41',hold,'Adjacent damaged-button views with similar patterned ground or placket near R054 to R057.')
extra_hold('53 55-56',hold,'Same short plain-placket series as R044 to R046.')
extra_hold('57',strong,'Check placket and acquisition sequence around R047.')
extra_hold('65-69',hold,'Close patterned shirt views around R060 and R061.')
extra_hold('70-73',hold,'Spot series on coarse mesh around R005 to R008.')
extra_hold('76 122',hold,'Strong shading correlation and adjacent capture near R009.')
extra_hold('2 81-86 123-124',hold,'Close brushed-fabric series around R012.')
extra_hold('87-89 91 125',hold,'Ribbed surface near R013, R014 or G0333, or a recorded sibling.')
extra_hold('95',strong,'Same 9836 prefix and marks near G2382.')
extra_hold('99',strong,'Normalized timestamp and feature alignment to R043.')
extra_hold('103-104',hold,'Near IMG_8502 in the frayed-hole series.')
assert {k for k in reasons if k.startswith('T')}=={ids[g] for g in left}
assert set(reasons)<=set(ids.values())
graph=nx.Graph((a,b) for a,b,e in G.edges(data=True) if e['weight']==0)
for c in nx.connected_components(graph):
    seen={reasons.get(ids.get(g),('other',))[0] in (hold,strong) for g in c if g in ids and ids[g].startswith(('T','U'))}
    assert len(seen)<2,c
geom=read(HERE/'geometry.csv')
fresh=read(HERE/'crosscheck.csv')+read(HERE/'adjacent_geometry.csv')+read(HERE/'remaining_geometry.csv')
metrics=defaultdict(list)
for x in geom+fresh:
    code=ids.get(x['left'],x['left'])
    metrics[code].append(x)
    if int(x['inliers'])>=6:
        assert reasons[code][0] in (hold,strong),code
adj=defaultdict(list)
for x in geom:
    if x['linked']=='1':
        adj[x['left'],x['right']].append(x)
assert set(adj)==set(pairs)
edges=[]
for (a,b),xs in sorted(adj.items()):
    edges.append(dict(code=ids[a],guard=ids[b],left=a,right=b,recorded_distance=G[a][b]['weight'],
                      comparisons=len(xs),min_distance=min(int(x['distance']) for x in xs),
                      best_inliers=max(int(x['inliers']) for x in xs),benchmark_guard=int(b in protected),
                      dispute_guard=int(b in disputed),family_disposition=reasons[ids[a]][0]))
save('links.csv',edges)
decisions=[]
for g,code in sorted(ids.items(),key=lambda x:x[1]):
    if code not in reasons:continue
    rows=metrics[code]
    hits=sorted({ids.get(x['right'],x['right']) for x in rows if int(x['inliers'])>=6})
    decisions.append(dict(code=code,group=g,files=sum(r['group']==g and r['split']=='train' for r in audit),
        decision=reasons[code][0],reason=reasons[code][1],max_inliers=max(int(x['inliers']) for x in rows),
        six_inlier_flags=' '.join(hits),max_correlation=max(float(x['corr']) for x in rows)))
save('decisions.csv',decisions)
priority=sorted([r for r in decisions if r['decision']==hold],key=lambda r:(-r['files'],r['code']))
save('priority.csv',priority)
outputs=[]
exclude=set()
for r in audit:
    if r['split']!='train':continue
    code=ids.get(r['group'],'')
    if code not in reasons:continue
    decision,why=reasons[code]
    if decision!=keep:exclude.add(r['case'])
    outputs.append(dict(case=r['case'],code=code,group=r['group'],source=r['source'],target=r['target'],
        sha256=r['sha256'],original_warning=r['direct_warning'],decision=decision,reason=why,training_release=0))
save('photo_decisions.csv',outputs)
print(Counter((r['original_warning'],r['decision']) for r in outputs))
print(Counter((x['code'][0],x['decision']) for x in decisions))
assert len({x['case'] for x in outputs if x['original_warning']=='True'})==551
assert not any(x['role']!='shared' for x in audit if x['case'] in exclude)
assert not set(x['sha256'] for x in audit)&set(x['sha256'] for x in disputes)
assert not json.loads((J/'design.json').read_text())['training_enabled']
assert all(x['status']=='BLOCKED' for x in read(J/'runs.csv'))
with zipfile.ZipFile(HERE.parent/'inputs.zip') as z:
    m=json.loads(z.read('manifest.json'))
    assert not m['released']
    assert {(x['case'],x['sha256'],x['split']) for x in m['items']}=={(x['case'],x['sha256'],x['split']) for x in audit}
drafts=[]
for arm in ('baseline','diverse'):
    rows=[r for r in audit if r['case'] not in exclude and r['split']=='train' and r['role'] in ('shared',arm+'_only')]
    assert not {x['group'] for x in rows}&bad and not {x['sha256'] for x in rows}&excluded
    assert not {x['component'] for x in rows}&{x['component'] for x in audit if x['split']!='train'}
    assert len(rows)==1018-len(exclude)
    assert set(m['classes']+['background'])=={r['target'] for r in rows}
    print(arm,len(rows),Counter(x['target'] for x in rows),Counter(x['source'] for x in rows),sum(len(json.loads(x['boxes'])) for x in rows))
    drafts.append({x['case'] for x in rows})
    save(arm+'_draft.csv',[dict(**r,screen=reasons.get(ids.get(r['group']),('outside original warnings',))[0],training_release=0) for r in rows])
assert len(drafts[0]^drafts[1])==30
print('direct inherited',sum(x['min_distance']>12 for x in edges))
