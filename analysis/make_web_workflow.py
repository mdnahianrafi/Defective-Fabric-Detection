from pathlib import Path
import base64, io, json, sys, zipfile
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

def draw(result, out):
    photo = Image.open(io.BytesIO(base64.b64decode(result["image"])))
    fig, ax = plt.subplots(figsize=(14, 3))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0,1400), ylim=(300,0))
    ax.axis("off")
    ink, teal = "#16344a", "#006e62"
    def box(x,y,w,h,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=9",fc=color,ec="none"))
    def text(x,y,t,size=12,color=ink):
        ax.text(x,y,t,ha="center",va="center",fontsize=size,color=color,weight="bold")
    # The browser sends one photo and receives the filtered detections.
    for x in (5, 1065):
        box(x,55,330,199,ink)
        box(x+8,63,314,179,"#f2f7f7")
        box(x+148,248,34,30,ink)
        box(x+107,273,116,9,ink)
        ax.imshow(photo,interpolation="none",extent=(x+16,x+216,224,74),zorder=2)
    text(170,26,"1   Upload photo",20)
    text(1230,26,"4   Review results",20)
    text(274,117,"Ready",15)
    box(229,145,90,43,teal)
    text(274,166,"Inspect",14,"white")
    text(1331,89,"Stains",16,ink)
    colors=["#8f381b","#125d5f","#50418d","#395e22"]
    for i,d in enumerate(result["detections"],1):
        a,b,c,e=d["box"]
        x,y=1081+a*200,74+b*150
        for stroke,width in [("white",2.8),(colors[i-1],1.5)]:
            ax.add_patch(Rectangle((x,y),(c-a)*200,(e-b)*150,fill=False,ec=stroke,lw=width,zorder=3))
        ax.text(x+2,y+2,str(i),va="top",fontsize=9,color="white",bbox=dict(fc=colors[i-1],ec="none",pad=1),zorder=4)
        text(1331,96+29*i,f"{i}  {d['score']:.2%}",13,colors[i-1])
    box(407,5,586,281,"#eaf3f4")
    text(700,29,"Local Flask server",19)
    for center,title,lines in [
        (548,"2   Prepare image",["Check the file.","Resize and pad","to 640 × 640 pixels."]),
        (852,"3   RF-DETR Nano",["Locate defects and","score each box.","Keep scores at or","above the cutoff."])]:
        box(center-128,55,256,199,"white")
        text(center,85,title,17,teal)
        for j,line in enumerate(lines):
            ax.text(center,125+32*j,line,ha="center",va="center",fontsize=16,color=ink)
    for start,end in [(339,404),(678,722),(996,1061)]:
        ax.annotate("",xy=(end,155),xytext=(start,155),arrowprops=dict(arrowstyle="-|>",lw=2.5,color=teal,mutation_scale=18))
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/"Fig6.pdf")

    plt.close(fig)

def compose(out):
    """Place browser captures below the compact workflow."""
    import fitz
    # Preserve the Matplotlib paths and the native pixels of both captures.
    with fitz.open() as doc:
        page = doc.new_page(width=420, height=368)
        with fitz.open(stream=(out/"Fig6.pdf").read_bytes(), filetype="pdf") as source:
            page.show_pdf_page(fitz.Rect(0, 0, 420, 90), source, 0)
        panels = [(5, "upload", "A   Upload and preview"),
                  (215, "result", "B   Inspection result")]
        for left, name, title in panels:
            width = fitz.get_text_length(title, fontname="hebo", fontsize=10)
            page.insert_text((left+100-width/2, 110), title,
                             fontname="hebo", fontsize=10, color=(0.09, 0.2, 0.29))
            page.insert_image(fitz.Rect(left, 118, left+200, 368),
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
