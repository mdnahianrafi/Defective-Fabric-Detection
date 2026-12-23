from review import *
from PIL import ImageEnhance
sets=[
('2 18 23 19 22', '44 45 46'),('3 4 10 12','G1682 15'),('13 14 35 36','65 G2555'),('29 30 31 32 33 34','59 60'),
('37 39 40 42 43','5 6'),('44 45 46','7 8'),('47 48 49 50 51','9 10'),('52 53 54 55 56 57 58 59','11'),
('60 61 62 63 123','12 13 14'),('64 65 66','13 14 G0333'),('68 69 70 71 72','49'),('74 75 76 77 78','G2382'),
('80 81 86','39 41 42 69'),('83 84 85','64 66 67 68'),('89 90 91 92 93 94 95','58'),('97 98 96','58'),
('99 100 101 102 103','38 62'),('110 111 112 113 114','40 41 43'),('118 119','62'),('122 124','4 2')]
if __name__=='__main__':
    for page in range(5):
        sheet=Image.new('RGB',(9*154,4*180),'#142430')
        draw=ImageDraw.Draw(sheet)
        for j,(aa,bb) in enumerate(sets[page*4:page*4+4]):
            for i,k in enumerate([pick(left[int(n)-1]) for n in aa.split()]+[n if n.startswith('G') else pick(right[int(n)-1]) for n in bb.split()]):
                with Image.open(PHOTOS/data[k]['path']) as im:
                    tile=ImageOps.contain(ImageOps.autocontrast(im.convert('L'),cutoff=.5),(152,152))
                x,y=i*154,j*180
                sheet.paste(tile,(x,y))
                draw.text((x,y+153),ids.get(data[k]['group'],k)+' '+short(k),fill='orange' if k in guards else 'white')
        sheet.save(HERE/f'compare{page}.jpg',quality=92)
