"""Generate precision/recall, workload and occlusion plots from the paired release."""
from html import escape
import json
from pathlib import Path
import numpy as np
from screen import ROOT, read, scores, labels

DEST=Path(__file__).with_name('screening')
INK='#352038'
MUTED='#685868'
RUST='#A23F2C'
GREEN='#14675E'
COLORS=(GREEN,RUST)
def text(x,y,value,size=17,color=INK,weight=400,anchor='start'):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
def line(x,y,X,Y,color='#DCD1C9',w=1):
    return f'<path d="M{x:.1f},{y:.1f} L{X:.1f},{Y:.1f}" stroke="{color}" stroke-width="{w}"/>'
def canvas(title,subtitle,h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 {h}" role="img"><title>{escape(title)}</title>',
            f'<rect width="940" height="{h}" rx="20" fill="#fff9ef"/><g font-family="Segoe UI, Arial, sans-serif">',
            text(34,47,title,27,INK,700),text(34,78,subtitle,17,MUTED)]
def legend(svg,x,y):
    for i,name in enumerate(['DINOv3','DINOv3 + texture']):
        a=x+i*145
        svg.extend([line(a,y-5,a+24,y-5,COLORS[i],4),text(a+32,y,name,16,COLORS[i],600)])
def save(svg,fn):
    (DEST/fn).write_text('\n'.join(svg+['</g></svg>'])+'\n',encoding='utf8',newline='\n')

def main():
    stats=json.loads((DEST/'summary.json').read_text())
    rows=read(ROOT/'holdout.tsv')
    y=labels(rows)
    mean=np.array(stats['per_seed']).mean(axis=1)
    svg=canvas('What would a reviewer need to inspect?',
        '707 holdout photos  /  Three seeds  /  Thresholds chosen for 99% recall on validation photos',452)
    svg.append(text(42,126,'Precision',16,MUTED,600))
    legend(svg,562,129)
    for tick in [.5,.6,.7,.8,.9,1]:
        Y=363-416*(tick-.5)
        svg.extend([line(84,Y,465,Y),text(72,Y+5,f'{tick:.0%}',14,MUTED,400,'end')])
    for t in [0,.25,.5,.75,1]:
        x=84+t*381
        svg.extend([line(x,155,x,363),text(x,389,f'{t:.0%}',14,MUTED,400,'middle')])
    svg.append(text(275,421,'Recall',16,MUTED,600,'middle'))
    for j,s in enumerate(scores(rows)):
        order=np.argsort(-s,kind='stable')
        ends=np.flatnonzero(np.r_[s[order][1:]!=s[order][:-1],True])
        tp=np.cumsum(y[order])[ends]
        r=tp/y.sum();p=tp/(ends+1)
        points=' '.join(f'{84+381*a:.2f},{363-416*(b-.5):.2f}' for a,b in zip(r,p))
        svg.append(f'<polyline fill="none" stroke="{COLORS[j//3]}" stroke-width="2" stroke-opacity=".68" points="{points}"/>')
    for k,(name,col) in enumerate([('Recall',2),('False alarms',0),('Missed photos',1),('Review load',4)]):
        top=177+k*59
        svg.extend([text(512,top,name,17,MUTED),line(512,top+17,907,top+17)])
        for arm in range(2):
            v=mean[arm,col]
            svg.append(text(770+128*arm,top,f'{v:.2%}' if col>=2 else f'{v:.2f}',19,COLORS[arm],600,'end'))
    svg.append(text(512,417,'Curves show individual runs. Table shows means.',15,MUTED))
    save(svg,'review.svg')
    if 'perturbations' not in stats:return
    svg=canvas('How often does a decision change?',
               '100 sampled photos  /  Average switches per 100 compared with the same unmodified photo',448)
    legend(svg,578,117)
    modes=[('center','Center patch'),('edge','Edge patch'),('dim','Brightness −20%'),('bright','Brightness +20%')]
    data=np.array([stats['perturbations'][m]['changed'] for m,_ in modes]).mean(axis=-1)
    scale=max(data.max(),1.)
    for j,(_,label) in enumerate(modes):
        yy=157+65*j
        svg.append(text(35,yy+12,label,18,INK,600))
        for k in (0,1):
            x=240+data[j,k]*561/scale
            cy=yy+22*k
            svg.extend([line(240,cy,805,cy,'#eee5d9',11),line(240,cy,x,cy,COLORS[k],11),
                        text(885,cy+6,f'{data[j,k]:.2f}',17,COLORS[k],600,'end')])
    svg.append(text(35,423,'Both patches cover 6.25% of the central square, up to pixel rounding. Neither isolates the specimen.',16,MUTED))
    save(svg,'changes.svg')
if __name__=='__main__':main()
