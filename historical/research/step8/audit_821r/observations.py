"""Manual observations keyed to the immutable contact-sheet order."""
from screen import *
from collections import Counter
rows=list(csv.DictReader(open(D/'manifest.csv')))
assert len(rows)==651
def mark(spec,category,reason):
    for part in spec.split():
        a,*b=map(int,part.split('-'))
        for n in range(a,(b or [a])[0]+1):
            r=rows[n-1]
            assert 'screen' not in r and int(r['index'])==n
            r.update(screen=category,observation=reason,sheet=f'sheet{(n-1)//60+1:02}.jpg')
mark('1-55 59-137 141-171','button','Button or fastening visible. Archive fault criterion unresolved.')
mark('56-58 172','button_context','Additional buttons visible outside annotation. Compare fastening state before deciding completeness.')
mark('138-140','button_pair','Two button boxes. Confirm each fault separately.')
mark('173-184 200-204 214-217 225-232 236-238 245 250-252 258-260 270-275 283-286 309-311 328-333 377-379 386-400 408 412 422-428','dark_spot','Localized dark mark. Distinguish stain, opening and color change using source evidence.')
mark('185-193 218-221 246-249 261-266 287-289 296-299 343-345 402-404','low_contrast','Weave or broad shading dominates. Verify boundaries without contrast enhancement.')
mark('194-199 222-224 239-241 267-269 312-317 321-327 334-336 347-350 401 405-407 413-415 419-421 432-438','patch','Irregular or diffuse mark visible. Check stain versus color label and boundary.')
mark('205-213 242-244 253-257 276-282 293-295 318-320 337-342 346 351-353 370-376 380-385 409-411 416-418 429-431','multiple','Multiple annotated regions. Check each small or partial mark and completeness at original size.')
mark('233-235 290-292 439-441','grouping','Several dark lobes in one box. Check continuity at native size before splitting.')
mark('300-308 354-369','bright_seam','Light area intersects stitching or seam. Separate illumination and fabric variation from actual discoloration.')
mark('442-455 465-478 637-651','line_seam','Linear feature near seam, fold or stitch path. Verify strand origin and competing defects.')
mark('456-464 496-513 620-630','weave','Broad or elongated box over repetitive weave or checks. Isolate a distinct strand before acceptance.')
mark('479-481 514-516 551-553 584-589 617-619 634-636','short_strand','Short contrasting thread-like feature. Verify attachment versus surface lint or stitch.')
mark('482-495 517-534 554-567','pattern_mark','Localized interruption in checked pattern. Confirm yarn versus weave or fastening detail.')
mark('535-550 601-616','pattern_line','Thin line along checked material. Check pattern boundary versus anomalous yarn.')
mark('568-583 590-597','extent','Bright short feature within much longer box. Verify full strand trajectory before tightening.')
mark('598-600 631-633','faint','Faint line or compact contrast change. Source material needed to resolve type.')
assert all('screen' in r for r in rows)
for r in rows:
 r['priority']='first' if r['geometry'] or r['screen'] in {'button_context','grouping','bright_seam','extent','low_contrast','weave','faint'} else 'standard'
 r['decision']='provisional'
write('review.csv',rows)
print(Counter(r['screen'] for r in rows))
print(Counter((r['target'],r['priority']) for r in rows))
print(Counter(r['geometry'] for r in rows))
