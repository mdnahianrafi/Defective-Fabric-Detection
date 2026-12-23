"""Rescore existing Step 8.10 traces only. No fitting or threshold search."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'extended_30'))
from metrics import assess

manifest = list(csv.DictReader((ROOT.parent/'pilot_02/manifest.csv').read_text().splitlines()))
assert len({r['group'] for r in manifest}) == len(manifest) == 35
for split in ('train','val'):
    rows = [r for r in manifest if r['split']==split]
    print(split,len(rows),sum(int(r['boxes'])>0 for r in rows),sum(int(r['boxes']) for r in rows))

summary = []
for mode,cap in [('validation',300),('export',100),('square300',300)]:
    data = json.loads((ROOT.parent/'extended_30/trace_810'/f'{mode}.json').read_text())
    for cutoff in (.001,.25):
        # Apply the original cap before removing invalid boxes. Never backfill.
        pred = {k:[b for b in d['native'][:cap] if b[4]>=cutoff] for k,d in data.items()}
        stats = assess(pred,manifest)
        cases = list(stats['cases'].values())
        refs = sum(c['references'] for c in cases)
        positives = [c for c in cases if c['references']]
        negatives = [c for c in cases if not c['references']]
        assert (refs,len(positives),len(negatives))==(4,3,4)
        valid = sum(c['valid'] for c in cases)
        hits = stats['hits_floor']
        summary.append(dict(path=mode,cap=cap,cutoff=cutoff,invalid=stats['invalid'],
            valid=valid,matched=hits,unmatched_predictions=valid-hits,missed_boxes=refs-hits,
            precision=hits/valid if valid else None,recall=hits/refs,
            positive_photos_with_alarm=sum(c['valid']>0 for c in positives),
            positive_photos_with_match=sum(bool(c['hits']) for c in positives),
            negative_photos_with_alarm=sum(c['valid']>0 for c in negatives)))
with (ROOT/'operating_points.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=summary[0])
    writer.writeheader()
    writer.writerows(summary)
