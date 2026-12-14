"""Re-encode matched, equal-area image perturbations for the screening study."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from texture import compute_texture_features

MODES=("original","center","edge","dim","bright")
SEEDS=(35,137,811)
SHA="45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941"

def modify(im,mode,ident):
    if mode=="original": return im
    if mode in ("dim","bright"):
        return ImageEnhance.Brightness(im).enhance(.8 if mode=="dim" else 1.2)
    w,h=im.size
    # Keep the two equal-size patches within the square seen by the image encoder.
    side=min(w,h)
    x,y=(w-side)//2,(h-side)//2
    m=max(1,side//4)
    mid=(side-m)//2
    pos=(mid,mid)
    if mode=="edge":
        k=int(hashlib.sha256(ident.encode()).hexdigest(),16)%4
        pos=[(mid,0),(mid,side-m),(0,mid),(side-m,mid)][k]
    a,b=x+pos[0],y+pos[1]
    result=im.copy()
    ImageDraw.Draw(result).rectangle((a,b,a+m-1,b+m-1),fill=(123,116,103))
    return result

def sample(data,part,n):
    rng=np.random.default_rng(35)
    seen=set()
    output=[]
    for label in (0,1):
        candidates=np.flatnonzero((data['split']==part)&(data['y']==label))
        count=0
        for k in rng.permutation(candidates):
            if data['g'][k] in seen:continue
            seen.add(data['g'][k]);output.append(k);count+=1
            if count==n:break
        assert count==n
    return output

def main():
    import torch
    import timm
    from torchvision import transforms as T
    from torch import nn
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('images','features','weights','heads','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    a=parser.parse_args()
    torch.set_num_threads(5)
    with a.weights.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    net=timm.create_model("vit_large_patch16_dinov3.lvd1689m",pretrained=True,num_classes=0,
        img_size=512,pretrained_cfg_overlay={"file":str(a.weights)}).eval().to(a.device)
    tf=T.Compose([T.Resize(512),T.CenterCrop(512),T.ToTensor(),
                  T.Normalize([.485,.456,.406],[.229,.224,.225])])
    with np.load(a.features) as d:data=dict(d)
    with np.load(a.heads/'validation.npz') as d:val=dict(d)
    classifiers={}
    for seed in SEEDS:
        for arm in "BC":
            key=f"{arm}-{seed}"
            head=nn.Sequential(nn.LayerNorm(1045),nn.Linear(1045,512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,2))
            head.load_state_dict(torch.load(a.heads/(key+'.pt'),map_location="cpu",weights_only=True))
            classifiers[key]=head.eval()
    a.out.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():
        for part,n in [('val',3),('test',50)]:
            indices=sample(data,part,n)
            for j,k in enumerate(indices):
                ident=str(data['ids'][k])
                dest=a.out/(part+'-'+ident+'.tsv')
                if dest.exists():continue
                with Image.open(a.images/ident) as im:
                    views=[modify(im.convert('RGB'),mode,ident) for mode in MODES]
                texture=np.stack([compute_texture_features(x) for x in views])
                t=torch.tensor((texture-val['center'])/val['scale'],dtype=torch.float32)
                embeddings=net(torch.stack([tf(x) for x in views]).to(a.device)).float().cpu()
                agreement=torch.cosine_similarity(embeddings[0:1],torch.from_numpy(data['x'][k:k+1]).float()).item()
                if agreement<.999:raise ValueError("Check original encoder cache order")
                predictions={}
                for key,head in classifiers.items():
                    features=torch.cat((embeddings,t if key.startswith('C') else torch.zeros_like(t)),dim=1)
                    predictions[key]=head(features).softmax(1)[:,1].tolist()
                with dest.with_suffix('.tmp').open('w',newline='') as f:
                    w=csv.writer(f,delimiter='\t',lineterminator='\n')
                    w.writerow(['id','group','label','mode','cosine',*predictions])
                    for i,mode in enumerate(MODES):
                        w.writerow([ident,data['g'][k],data['y'][k],mode,agreement,*[v[i] for v in predictions.values()]])
                dest.with_suffix('.tmp').replace(dest)
                if j%10==0 or j==len(indices)-1:print(part,j+1,len(indices),agreement,flush=True)
if __name__=='__main__':main()
