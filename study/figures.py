"""Render three static vector figures from the published data, without photos."""
from html import escape
import json
from pathlib import Path
from replay import compute

ROOT=Path(__file__).resolve().parent
stats,rows,preds=compute()
ink="#352038"
rust="#A23F2C"
teal="#206860"
quiet="#6C5963"
paper="#FFF9EF"


def start(title,caption,height):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" role="img">',
            f'<title>{escape(title)}</title><rect width="900" height="{height}" rx="22" fill="{paper}"/>',
            f'<g font-family="Segoe UI,Arial,sans-serif" fill="{ink}">',
            text(36,47,title,27,ink,700),text(36,77,caption,17,quiet)]


def text(x,y,s,size=18,color=ink,bold=400,anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{escape(str(s))}</text>'


def line(x,y,end,color,width):
    return f'<path d="M{x} {y} H{end}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'


def save(name,items):
    (ROOT/(name+".svg")).write_text("\n".join([*items,"</g></svg>"])+"\n",encoding="utf8")


chart=start("Does texture help the encoder?","Mean meteorite F1 across three seeds   /   707 held-out training-pool photos",358)
for i,(key,label) in enumerate(zip("ABCD",["Texture only","DINOv3","DINOv3 + texture","Fusion + four views"])):
    y=120+48*i
    color=teal if i==1 else rust
    val=stats[key]["mean"][0]
    chart.extend([text(36,y+6,key,18,color,700),text(76,y+6,label),line(286,y,758,"#EEDFD2",14),
                  line(286,y,286+472*val,color,14),text(865,y+6,f"{val:.4f}",19,ink,700,"end")])
chart.extend([text(286,300,"0",15,quiet),text(758,300,"1.0",15,quiet,400,"end"),
              text(36,334,"C minus B   −0.0022    ·    Paired 95% interval   −0.0076 to +0.0032",18,ink,600)])
save("ablation",chart)

chart=start("What changed when texture was added?","Seed 35   /   Every dot is one error on the same holdout",328)
for i,(k,label) in enumerate([("B","DINOv3"),("C","DINOv3 + texture")]):
    y=164+62*i
    chart.append(text(36,y+6,label,19,ink,600))
    for col,(color,count,title) in enumerate([(rust,stats[k]["confusion"][0][1],"False alarms"),
                                             (teal,stats[k]["confusion"][0][2],"Missed meteorites")]):
        x=297+col*302
        if not i:
            chart.append(text(x,121,title,18,color,700))
        chart.append(text(x,y+7,count,21,color,700))
        for j in range(count):
            chart.append(f'<circle cx="{x+42+j*26}" cy="{y}" r="9" fill="{color}"/>')
chart.extend([line(36,263,864,"#EADACA",1),text(36,301,"Two fewer false alarms came at the cost of three additional misses.",19)])
save("errors",chart)

chart=start("What the camera sees","Training set only   /   Median and middle 50% of each measurement",406)
data=json.loads((ROOT/"results/training_stats.json").read_text())
for i,(key,label) in enumerate([("brightness","Mean brightness"),("local_sd_15","Local variation · 15 px"),
                              ("global_sd","Global contrast"),("edge","Sobel magnitude")]):
    y=151+i*62
    groups=data[key]
    scale=300/max(r[2] for r in groups)
    chart.append(text(36,y+6,label,18,ink,600))
    for j,((lo,md,hi),color) in enumerate(zip(groups,[rust,teal])):
        v=y+(-8 if j==0 else 8)
        chart.extend([line(286,v,586,"#F1E7D9",3),line(286+lo*scale,v,286+hi*scale,color,6),
                      f'<circle cx="{286+md*scale}" cy="{v}" r="6" fill="{color}"/>',
                      text(713+143*j,y+6,f"{md:.1f}",18,color,600,"end")])
chart.extend([text(713,113,"Rock",16,rust,700,"end"),text(856,113,"Meteorite",16,teal,700,"end"),
              text(36,388,"Each row has its own scale. Brightness provides context outside the 21 features.",16,quiet)])
save("features",chart)
