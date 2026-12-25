from pathlib import Path
import base64, io, json, sys, zipfile
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

def draw(result, out):
    photo = Image.open(io.BytesIO(base64.b64decode(result["image"])))
    fig, ax = plt.subplots(figsize=(10, 7.1))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0,1000), ylim=(710,0))
    ax.axis("off")
    ink, teal = "#16344a", "#006e62"
    def box(x,y,w,h,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=9",fc=color,ec="none"))
    def text(x,y,t,size=12,color=ink):
        ax.text(x,y,t,ha="center",va="center",fontsize=size,color=color,weight="bold")
    # Two views of the same browser, connected through the local Flask API.
    for y in (50, 422):
        box(10,y,425,246,ink)
        box(19,y+9,407,222,"#f2f7f7")
        box(204,y+240,38,28,ink)
        box(151,y+263,144,9,ink)
        ax.imshow(photo,interpolation="none",extent=(29,261,y+207,y+33),zorder=2)
    text(222,24,"1   Upload a fabric photo",16)
    text(222,395,"4   Review the result",16)
    text(344,126,"Photo ready",12)
    box(273,158,142,44,teal)
    text(344,180,"Inspect photo",11,"white")
    text(344,485,"Visible stains",12,"#943610")
    colors=["#8f381b","#125d5f","#50418d","#395e22"]
    for i,d in enumerate(result["detections"],1):
        a,b,c,e=d["box"]
        x,y=29+a*232,455+b*174
        for stroke,width in [("white",2.8),(colors[i-1],1.5)]:
            ax.add_patch(Rectangle((x,y),(c-a)*232,(e-b)*174,fill=False,ec=stroke,lw=width,zorder=3))
        ax.text(x+2,y+2,str(i),va="top",fontsize=9,color="white",bbox=dict(fc=colors[i-1],ec="none",pad=1),zorder=4)
        text(344,494+27*i,f"{i}     {d['score']:.2%}",12,colors[i-1])
    box(615,50,375,618,"#eaf3f4")
    text(803,88,"Local Flask server",17)
    for y,title,lines in [
        (126,"2   Prepare the photo",["Check the file and resize it","to fit a 640 × 640 canvas.","Pad the remaining space."]),
        (382,"3   Run RF-DETR Nano",["Locate possible defects.","Assign a class and score","to each box. Keep boxes","scoring 25% or higher."])]:
        box(634,y,337,225,"white")
        text(803,y+39,title,15,teal)
        for j,line in enumerate(lines):
            ax.text(803,y+86+30*j,line,ha="center",va="center",fontsize=13,color=ink)
    text(802,637,"Map boxes to the original photo",12)
    for start,end in [((438,175),(612,175)),((803,351),(803,382)),((612,544),(438,544))]:
        ax.annotate("",xy=end,xytext=start,arrowprops=dict(arrowstyle="-|>",lw=2,color=teal,mutation_scale=16))
    text(525,149,"POST /inspect",12,teal)
    text(525,201,"Photo",12)
    text(525,518,"API response",12,teal)
    text(525,573,"Boxes, labels",12)
    text(525,597,"and scores",12)
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/"Fig6.pdf")

    plt.close(fig)

def compose(out):
    """Place browser captures below the compact workflow."""
    import fitz
    # Preserve the Matplotlib paths and the native pixels of both captures.
    with fitz.open() as doc:
        page = doc.new_page(width=420, height=478)
        with fitz.open(stream=(out/"Fig6.pdf").read_bytes(), filetype="pdf") as source:
            page.show_pdf_page(fitz.Rect(0, 0, 420, 209), source, 0)
        panels = [(5, "upload", "A   Upload and preview"),
                  (215, "result", "B   Inspection result")]
        for left, name, title in panels:
            width = fitz.get_text_length(title, fontname="hebo", fontsize=10)
            page.insert_text((left+100-width/2, 222), title,
                             fontname="hebo", fontsize=10, color=(0.09, 0.2, 0.29))
            page.insert_image(fitz.Rect(left, 228, left+200, 478),
                              filename=str(out/f"web-{name}.png"))
        (out/"Fig6.pdf").write_bytes(doc.tobytes(deflate=True))
        pix = page.get_pixmap(dpi=450)
        Image.frombytes("RGB", (pix.width, pix.height), pix.samples).save(
            out/"Fig6.tif", compression="tiff_lzw", dpi=(450,450))

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"demo"))
    import app
    with zipfile.ZipFile(sys.argv[1]) as archive:
        case = next(r for r in json.loads(archive.read("manifest.json"))["items"] if r["case"]=="P06")
        data = archive.read(case["file"])
    response = app.app.test_client().post("/inspect",headers={"X-Fabric-Demo":"1"},data={"photo":(io.BytesIO(data),"P06.jpg")})
    if response.status_code != 200:
        raise RuntimeError(response.get_data(as_text=True))
    draw(response.json,Path(sys.argv[2]))

    # Browser captures must be placed in the output folder before composition.
    compose(Path(sys.argv[2]))
