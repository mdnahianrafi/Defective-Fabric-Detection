import csv,json,zipfile,io
from PIL import Image,ImageDraw
r=list(csv.DictReader(open('sample_comparison.csv')))
t={a['case']:a for a in csv.DictReader(open('fold_full_train.csv'))}
u={a['id']:a for a in json.load(open('step_8_21m_review.json'))['answers']}
with zipfile.ZipFile('Fabric_Detection_821M.zip') as z:
 for page in range(3):
  sheet=Image.new('RGB',(1200,1500),'#192830')
  for i,a in enumerate(r[page*10:page*10+10]):
   x,y=i%2*600,i//2*300
   im=Image.open(io.BytesIO(z.read('pool/'+a['case']+'.jpg'))).convert('RGB')
   ann=im.copy()
   d=ImageDraw.Draw(ann)
   for boxes,col in [(json.loads(t[a['case']]['xyxy']),'cyan'),([b['xyxy'] for b in u[a['id']]['boxes']],'orange')]:
    for box in boxes:d.rectangle(box,outline=col,width=3)
   sheet.paste(im.resize((274,274)),(x,y+20))
   sheet.paste(ann.resize((274,274)),(x+280,y+20))
   ImageDraw.Draw(sheet).text((x,y),a['id']+' '+a['case']+' '+a['target'],fill='white')
  sheet.save(f'adjudication_{page+1}.jpg',quality=94)
