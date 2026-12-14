"""Encode original images or add three flipped views to a frozen feature cache."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
from torchvision import transforms as T


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("images","weights","out"):
        p.add_argument("--"+key,type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--labels",type=Path)
    source.add_argument("--features",type=Path)
    p.add_argument("--batch",type=int,default=4)
    a=p.parse_args()
    device="cuda" if torch.cuda.is_available() else "cpu"
    print(device,torch.__version__,timm.__version__,hashlib.sha256(a.weights.read_bytes()).hexdigest(),flush=True)
    net=timm.create_model("vit_large_patch16_dinov3.lvd1689m",pretrained=True,num_classes=0,
        img_size=512,pretrained_cfg_overlay={"file":str(a.weights)}).eval().to(device)
    tf=T.Compose([T.Resize(512),T.CenterCrop(512),T.ToTensor(),
                  T.Normalize([.485,.456,.406],[.229,.224,.225])])
    def run(ids,op=None):
        values=[]
        for i in range(0,len(ids),a.batch):
            batch=[]
            for name in ids[i:i+a.batch]:
                with Image.open(a.images/str(name)) as im:
                    im=im.convert("RGB")
                    batch.append(tf(im if op is None else im.transpose(op)))
            values.append(net(torch.stack(batch).to(device)).float().cpu().numpy())
            if i%100==0:
                print(op,i,len(ids),flush=True)
        return np.concatenate(values)
    if a.labels:
        with a.labels.open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        names=[r["id"] for r in rows]
        np.savez(a.out,train_dino=run(names),train_y=[int(r["label"]) for r in rows],ids=names)
    else:
        data=np.load(a.features)
        ix=np.flatnonzero(data["split"]!="train")
        check=np.linspace(0,len(data["ids"])-1,32,dtype=int)
        orig=torch.from_numpy(data["x"][check]).float()
        fresh=torch.from_numpy(run(data["ids"][check]))
        minimum=torch.cosine_similarity(orig,fresh).min().item()
        print("Minimum agreement",minimum,flush=True)
        if minimum < .999:
            raise ValueError("Regenerate the single-view cache from labels first")
        ids=data["ids"][ix]
        views=[run(ids,op) for op in (Image.Transpose.FLIP_LEFT_RIGHT,
                Image.Transpose.FLIP_TOP_BOTTOM,Image.Transpose.ROTATE_180)]
        np.savez(a.out,ix=ix,ids=ids,views=np.stack(views),agreement=minimum)


if __name__=="__main__":
    main()
