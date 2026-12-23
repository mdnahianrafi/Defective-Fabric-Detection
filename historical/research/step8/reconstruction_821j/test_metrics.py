from metrics import score
names=['hole','tear','stain']
r=dict(width=80,height=80,target='hole',xyxy='[[0,0,10,10]]')
rows=[dict(r,case=k) for k in 'abcd']+[dict(r,case=k,target='background',xyxy='[]') for k in 'ef']
b=dict(type='hole',xyxy=[0,0,10,10],score=.6)
p=dict(a=[b,b],b=[dict(b,type='tear')],c=[],d=[dict(b,xyxy=[40,40,70,70])],e=[b],f=[dict(b,score=.12)])
v=score(rows,p,names)
assert [v[k] for k in ('TP','TN','FP','FN','matched_boxes','typed_recall','type_accuracy_given_match','predicted_boxes')]==[3,1,1,1,2,.25,.5,5]
assert v['by_type']['stain']['typed_recall'] is None
print('PASS scoring')
