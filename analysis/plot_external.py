"""Create the main paired external figure and supporting panels from the verified scores."""
import json
import fitz
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

root = Path(__file__).resolve().parents[1]/'results'
out = root/'plots'
out.mkdir(exist_ok=True)
data = json.loads((root/'paired_external.json').read_text())
models = list(data)
names = ['YOLO26n','Faster R-CNN','RF-DETR Nano']
arms = ['baseline','diverse']
colors = ['#225d86','#b34d17']
ink = '#182f42'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,
                     'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlepad':9})


def save(fig,stem):
    for ext in ['pdf','png']:
        fig.savefig(out/f'{stem}.{ext}',dpi=220,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def bars(ax,title,values,percent=True):
    y = np.arange(3)
    ax.set_title(title)
    for j,c in enumerate(colors):
        vals = np.asarray(values[j])*(100 if percent else 1)
        bars = ax.barh(y+(j-.5)*.34,vals,.30,color=c)
        for bar,v in zip(bars,vals):
            inside = v>78 if percent else v>max(map(max,values))*.78
            label = f'{v:.1f}%' if percent else f'{v:.2f}'
            ax.annotate(label,(v,bar.get_y()+.15),xytext=(-4 if inside else 4,0),
                        textcoords='offset points',ha='right' if inside else 'left',
                        va='center',color='white' if inside else ink,fontsize=9)
    ax.set_yticks(y,names)
    ax.invert_yaxis()
    if percent:
        ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
        ax.set_xlim(0,101)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dde5e8')
    ax.tick_params(length=0,pad=5)


def grid(stem,panels,cols=2):
    fig,axes = plt.subplots(len(panels)//cols,cols,figsize=(5.2*cols,2.75*(len(panels)//cols)+.35))
    for ax,(title,key,metric) in zip(axes.flat,panels):
        vals = [[data[m][a][key][metric] for m in models] for a in arms]
        bars(ax,title,vals,metric!='false_boxes_per_negative')
    fig.legend([Line2D([],[],lw=7,color=c) for c in colors],['Baseline','Diverse'],
               ncol=2,loc='upper center',frameon=False)
    fig.tight_layout(rect=(0,0,1,.94),w_pad=1.8,h_pad=1.6)
    save(fig,stem)


grid('external_sources',[
    ('A    External accuracy (164 photos)','External','accuracy'),
    ('B    BDFD9 recall (44 defective photos)','BDFD9','recall'),
    ('C    ISL-Knit accuracy (40 photos)','ISL-Knit','accuracy'),
    ('D    StitchingNet-Seg accuracy (80 photos)','StitchingNet','accuracy')])
grid('external_metrics',[(label,'External',key) for label,key in [
    ('Precision','precision'),('Recall','recall'),('Specificity','specificity'),
    ('F1 score','F1'),('AUROC','AUROC'),('False boxes per negative photo','false_boxes_per_negative')]])
grid('detection_AP',[(label+'   '+measure,group,metric)
      for label,group in [('BDFD9 holes','BDFD9 / hole'),('BDFD9 oil spots','BDFD9 / visible_stain'),
                          ('Pathirana stains','Pathirana')]
      for measure,metric in [('AP50','AP50'),('AP50–95','AP5095')]])
grid('photo_accuracy',[(label,key,'accuracy') for label,key in [
    ('Pathirana development (28)','Pathirana'),('External (164)','External'),
    ('External excluding empty labels (144)','Without empty labels'),('Descriptive pooled sample (192)','Combined')]])

fig,axes = plt.subplots(2,3,figsize=(10.6,6.3),layout='constrained')
for i,a in enumerate(arms):
    for j,m in enumerate(models):
        ax = axes[i,j]
        r = data[m][a]['External']
        cells = np.array([['TN','FP'],['FN','TP']])
        counts = np.array([[r[k] for k in row] for row in cells])
        frac = counts/counts.sum(axis=1,keepdims=True)
        ax.imshow(frac,vmin=0,vmax=1,cmap='Blues')
        for idx,v in np.ndenumerate(frac):
            ax.text(idx[1],idx[0],f'{cells[idx]}  {counts[idx]}\n{v:.1%}',ha='center',va='center',
                    color='white' if v>.55 else ink)
        ax.set_title(names[j]+' · '+a)
        ax.set_xticks([0,1],['Negative','Defect'])
        ax.set_yticks([0,1],['Negative','Defect'])
        if i: ax.set_xlabel('Predicted class')
        if not j: ax.set_ylabel('Reference class')
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
save(fig,'external_confusion')

fig,axes = plt.subplots(1,3,figsize=(11.2,3.65),layout='constrained')
for ax,m,name in zip(axes,models,names):
    ax.plot([0,1],[0,1],':',color='#9cadb8')
    for a,c in zip(arms,colors):
        d = data[m][a]['External']
        ax.plot(*zip(*d['roc']),color=c,label=f"{a.title()}   {d['AUROC']:.3f}",lw=2)
        ax.scatter(1-d['specificity'],d['recall'],s=42,color=c,edgecolors='white',zorder=4)
    ax.set(xlabel='False positive rate',title=name,xlim=(-.015,1.015),ylim=(-.015,1.015))
    ax.set_aspect('equal')
    ax.legend(loc='lower right',fontsize=9,title='AUROC',frameon=False)
axes[0].set_ylabel('True positive rate')
save(fig,'external_ROC')

# Assemble the five supporting panels with their interpretation on the same page.
panels = [
    ('external_confusion','Photo decisions on 164 external images',
     'Rows give the reference class. Percentages use the row total. The negative group includes 40 normal seams and 20 ISL-Knit images with empty labels. Any box at or above 0.25 triggers an alert.'),
    ('external_ROC','External score ranking',
     'Each point on a curve uses the highest box score per image across all labels. Circles mark the fixed cutoff of 0.25. The curves combine sources with different proportions of defects.'),
    ('external_metrics','External classification and review workload',
     'The first five panels report percentages. The last counts every box at or above 0.25 on the 60 negative images and divides by 60. One photo can generate several boxes.'),
    ('detection_AP','Class-specific average precision',
     'BDFD9 scores use all 44 selected images. Oil spots map to visible stains. Pathirana uses the 28 development photos. AP50 uses an overlap threshold of 0.50. AP50-95 averages ten thresholds from 0.50 to 0.95.'),
    ('photo_accuracy','Accuracy across image selections',
     'The 144-image selection excludes 20 ISL-Knit photos with no recorded defect. The pooled sample adds 28 development photos to all 164 external photos. These selections overlap.')]
with fitz.open() as book:
    for i,(stem,title,note) in enumerate(panels,1):
        with fitz.open(out/f'{stem}.pdf') as src:
            w,h = src[0].rect.width,src[0].rect.height
            page = book.new_page(width=w+48,height=h+157)
            page.insert_text((24,24),f'S9   /   {i} of 5     Post hoc comparison     |     Seed 1',fontsize=10)
            page.insert_text((24,51),title,fontname='hebo',fontsize=17)
            page.show_pdf_page(fitz.Rect(24,67,w+24,h+67),src,0)
            remaining = page.insert_textbox(fitz.Rect(24,h+82,w+24,h+151),note,fontsize=11,lineheight=1.25)
            if remaining < 0:
                raise ValueError(title)
    book.save(out/'external_supplement.pdf',garbage=4,deflate=True)
