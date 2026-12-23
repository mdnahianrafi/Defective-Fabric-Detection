import csv,glob
from collections import defaultdict
d=defaultdict(list)
for r in csv.DictReader(open('analysis_819/cases.csv')):
 if int(r['refs']) or int(r['valid']):d[(r['id'],r['refs'])].append((r['run'],r['hits'],r['valid']))
for k,v in sorted(d.items()):print(k,[x[1] for x in v] if k[1]!='0' else v)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey='row',layout='constrained')
for i,seed in enumerate([20261215,20261216,20261217]):
 for arm,color,label in [('control','#006b70','Pathirana only'),('combined','#a84a15','Pathirana + Islam')]:
  data=list(csv.DictReader(open(f'{seed}_{arm}/results.csv')))
  for j,key in enumerate(['train/box_loss','metrics/mAP50-95(B)']):
   axs[j,i].plot(range(1,31),[float(r[key])*(100 if j else 1) for r in data],color=color,label=label)
   axs[j,i].grid(axis='y',alpha=.2)
 axs[0,i].set_title(f'Seed {seed}')
 axs[1,i].set_xlabel('Epoch')
axs[0,0].legend(frameon=False)
axs[0,0].set_ylabel('Training box loss')
axs[1,0].set_ylabel('Live validation AP50–95 (%)')
fig.savefig('analysis_819/curves.png',dpi=180)
