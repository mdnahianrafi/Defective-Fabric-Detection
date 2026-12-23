"""Read the public ISL-Knit mirror's ZIP index and annotation records by HTTP range."""
import csv
from collections import Counter
import io
from pathlib import Path, PurePosixPath
from urllib.request import urlopen, Request
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
URL = "https://www.kaggle.com/api/v1/datasets/download/mdfaisalahmedrudro/isl-dataset-knitted"
SIZE = 14845343721

class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.offset = 0
        self.start = 0
        self.block = b""
    def seekable(self):
        return True
    def tell(self):
        return self.offset
    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, SIZE)[whence] + offset
        return self.offset
    def read(self, length=-1):
        start = self.offset
        length = min(SIZE-start, SIZE if length<0 else length)
        if length<=0:
            return b""
        if not (self.start <= start and start+length <= self.start+len(self.block)):
            end = min(SIZE-1,start+max(length,256*1024)-1)
            with urlopen(Request(URL,headers={"Range":f"bytes={start}-{end}"}),timeout=20) as response:
                assert response.status == 206
                expected=f"bytes {start}-{end}/{SIZE}"
                assert response.headers["Content-Range"]==expected,(response.headers["Content-Range"],expected)
                self.block=response.read(end-start+1)
                self.start=start
        self.offset+=length
        return self.block[start-self.start:start-self.start+length]

with ZipFile(RemoteZip()) as archive:
    info=[i for i in archive.infolist() if not i.is_dir()]
    with (HERE/"isl_knit_mirror_index.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["path","bytes","crc32"])
        writer.writerows((r.filename,r.file_size,f"{r.CRC:08x}") for r in info)
    print("Index",len(info),Counter(PurePosixPath(i.filename).parts[0] for i in info),flush=True)
    print("Metadata candidates", [i.filename for i in info if PurePosixPath(i.filename).suffix.lower() not in {".jpg",".jpeg",".png",".bmp",".txt",".webp"}][:70],flush=True)
    index={i.filename:i for i in info}
    photos={}
    for i in info:
        p=PurePosixPath(i.filename)
        if p.parts[0].casefold()=="full" and len(p.parts)==4 and p.parts[2]=="images":
            photos[str(p.parent.parent/"labels"/(p.stem+".txt"))]=i
    print("Full photo counts",Counter(PurePosixPath(i.filename).parts[1] for i in photos.values()),flush=True)
    labels=[i for i in info if i.filename in photos]
    missing=photos.keys()-index.keys()
    print("Known labels and missing labels",len(labels),len(missing),flush=True)
    for i in info:
        if i.filename.lower().endswith((".yaml",".yml")) and i.file_size<10000:
            print(i.filename,archive.read(i).decode("utf-8-sig"),flush=True)
    with (HERE/"isl_knit_mirror_labels.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["image","publisher_split","label_present","class_ids","box_count"])
        for i in sorted(labels,key=lambda x:x.header_offset):
            boxes=[line.split() for line in archive.read(i).decode("utf-8-sig").splitlines() if line.strip()]
            assert all(len(b)==5 and 0<=int(b[0])<7 and all(0<=float(v)<=1 for v in b[1:]) and min(map(float,b[3:]))>0 for b in boxes),i.filename
            writer.writerow([photos[i.filename].filename,PurePosixPath(i.filename).parts[1],1,
                             " ".join(map(str,sorted({int(b[0]) for b in boxes}))),len(boxes)])
        for key in sorted(missing):
            writer.writerow([photos[key].filename,PurePosixPath(key).parts[1],0,"",""])
    print("All mirror Full annotation files inspected.")
