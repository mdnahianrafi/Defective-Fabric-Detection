"""Faster R-CNN input adapter. Root is the extracted train or valid directory."""
from pathlib import Path
import json
import torch
from torchvision.io import read_image,ImageReadMode
class FabricDataset(torch.utils.data.Dataset):
    def __init__(self,root):
        self.root=Path(root)
        data=json.loads((self.root/'_annotations.coco.json').read_bytes())
        self.images=data['images']
        self.classes=['background']+[c['name'] for c in data['categories']]
        self.labels={i['id']:[] for i in self.images}
        for a in data['annotations']:
            self.labels[a['image_id']].append(a)
    def __len__(self):
        return len(self.images)
    def __getitem__(self,i):
        im=self.images[i]
        image=read_image(str(self.root/im['file_name']),mode=ImageReadMode.RGB).float()/255
        boxes,labels=[],[]
        for a in self.labels[im['id']]:
            x,y,w,h=a['bbox']
            boxes.append([x,y,x+w,y+h])
            labels.append(a['category_id'])
        return image,dict(boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
                          labels=torch.tensor(labels,dtype=torch.int64),image_id=im['id'])
