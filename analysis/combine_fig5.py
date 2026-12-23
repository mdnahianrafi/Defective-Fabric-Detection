"""Assemble the two plotted PDF panels using PyMuPDF and Pillow."""
import argparse
from pathlib import Path
import fitz
from PIL import Image


def combine(panel_a, panel_b, output):
    doc = fitz.open()
    page = doc.new_page(width=518.4, height=552)
    for path, top, title in [
        (panel_a, 0, "A    Development evaluation   |   Stained and clean fabric"),
        (panel_b, 413, "B    Training examples only   |   Hole, tear and broken button")]:
        page.draw_rect((0,top,518.4,top+18), color=None, fill=(.08,.18,.28))
        page.insert_text((6,top+12.5), title, fontname="hebo", fontsize=10, color=(1,1,1))
        with fitz.open(path) as panel:
            rect = panel[0].rect
            page.show_pdf_page(rect + (0,top+18,0,top+18),panel,0)
    output.mkdir(exist_ok=True,parents=True)
    doc.save(output/"Fig5.pdf",garbage=4,deflate=True)
    pix = page.get_pixmap(dpi=450)
    image = Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
    image.save(output/"Fig5.png",dpi=(450,450))
    image.save(output/"Fig5.tif",compression="tiff_lzw",dpi=(450,450))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("panel_a","panel_b","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    combine(args.panel_a,args.panel_b,args.output)

