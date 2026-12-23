from screen import *
import numpy as np
from collections import Counter
rows=list(csv.DictReader(open(D/'geometry.csv')))
result=[]
for r in rows:
    x,y,u,v=json.loads(r['xyxy'])
    if min(x,y,640-u,640-v)>2:continue
    im=np.asarray(Image.open(D/'photos'/(r['case']+'.jpg')).convert('L'))
    a=im[int(y):int(v+.999999),int(x):int(u+.999999)]
    result.append(dict(**r,near_black_fraction=round(float((a<=10).mean()),4)))
write('border.csv',result)
print(len(result),[(r['case'],r['box'],r['near_black_fraction']) for r in result if r['near_black_fraction']>.5 or 'tiny' in r['flags']])
