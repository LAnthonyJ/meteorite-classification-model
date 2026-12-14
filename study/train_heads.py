"""Lock all decisions on the validation partition before scoring any holdout image."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler
from torch import nn

SEEDS = (35, 137, 811)
CUTS = np.linspace(.05, .95, 91)


def choose(probs, y):
    positive = probs[:, None] >= CUTS
    score = 2 * (positive * y[:, None]).sum(0) / (positive.sum(0) + y.sum())
    best = int(score.argmax())
    return float(score[best]), float(CUTS[best])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--export-heads",action="store_true",help="Keep local checkpoints and validation scores for the screening study.")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data=np.load(args.work/"features.npz")
    views=np.load(args.work/"tta.npz")
    split, groups, labels=data["split"],data["g"],data["y"]
    tr, va, te=[np.flatnonzero(split==k) for k in ("train","val","test")]
    assert len(set(groups[tr])&set(groups[va]))==0
    assert len(set(groups[te])&set(groups[np.r_[tr,va]]))==0
    assert np.array_equal(views["ix"],np.flatnonzero(split!="train"))
    assert np.array_equal(views["ids"],data["ids"][views["ix"]])
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    x=torch.tensor(data["x"],dtype=torch.float32)
    raw=data["t"]
    t=torch.tensor(RobustScaler().fit(raw[tr]).transform(raw),dtype=torch.float32)
    y=torch.tensor(labels,dtype=torch.long)
    # Equal input dimension and initialization for B and C.
    inputs={"A":t,"B":torch.cat([x,torch.zeros_like(t)],1),"C":torch.cat([x,t],1)}
    for k,view in enumerate(views["views"]):
        flipped=x.clone()
        flipped[views["ix"]]=torch.tensor(view,dtype=x.dtype)
        inputs[str(k)]=torch.cat([flipped,t],1)

    @torch.no_grad()
    def predict(model,arm,idx):
        model.eval()
        keys=("C","0","1","2") if arm=="D" else (arm,)
        return np.mean([model(inputs[key][idx]).softmax(-1)[:,1].numpy() for key in keys],axis=0)

    locked={}
    models={}
    for seed in SEEDS:
        for arm in "ABC":
            torch.manual_seed(seed)
            dim=inputs[arm].shape[1]
            model=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,512),nn.GELU(),
                                nn.Dropout(.3),nn.Linear(512,2))
            optimizer=torch.optim.AdamW(model.parameters(),lr=4e-5,weight_decay=.02)
            loss_fn=nn.CrossEntropyLoss(label_smoothing=.1)
            best=-1.
            for epoch in range(1,21):
                model.train()
                order=np.random.default_rng(seed+epoch).permutation(tr)
                for start in range(0,len(tr),8):
                    idx=order[start:start+8]
                    optimizer.zero_grad(set_to_none=True)
                    loss=loss_fn(model(inputs[arm][idx]),y[idx])
                    loss.backward()
                    optimizer.step()
                score,cut=choose(predict(model,arm,va),labels[va])
                if score>best:
                    best,epoch0=score,epoch
                    state={k:v.detach().clone() for k,v in model.state_dict().items()}
                    locked[f"{arm}-{seed}"]=dict(epoch=epoch,cut=cut,val_f1=score)
                if epoch-epoch0>=8:
                    break
            model.load_state_dict(state)
            models[arm,seed]=model
            if arm=="C":
                val,cut=choose(predict(model,"D",va),labels[va])
                locked[f"D-{seed}"]=dict(epoch=epoch0,cut=cut,val_f1=val)
                models["D",seed]=model
            print(arm,seed,round(best,4),flush=True)
    (args.out/"decisions.json").write_text(json.dumps(locked,indent=2)+"\n")
    if getattr(args,"export_heads",False):
        scaler=RobustScaler().fit(raw[tr])
        probs={f"{a}-{s}":predict(models[a,s],a,va) for a in "BC" for s in SEEDS}
        np.savez(args.out/"validation.npz",ix=va,center=scaler.center_,scale=scaler.scale_,**probs)
        for seed in SEEDS:
            for arm in "BC":
                torch.save(models[arm,seed].state_dict(),args.out/f"{arm}-{seed}.pt")
    scores={f"{a}-{s}":predict(models[a,s],a,te) for a in "ABCD" for s in SEEDS}
    with (args.out/"holdout.tsv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(["id","group","label",*scores])
        for i,row in enumerate(te):
            writer.writerow([data["ids"][row],groups[row],labels[row],*[float(v[i]) for v in scores.values()]])
    # Training-only summaries, including brightness for context, outside the 21 descriptors.
    stats={}
    for j,(feature,values) in enumerate(zip(("brightness","local_sd_15","global_sd","edge","fft","entropy"),
            (data["brightness"],raw[:,5],raw[:,15],raw[:,17],raw[:,19],raw[:,20]))):
        stats[feature]=[np.percentile(values[tr][labels[tr]==c],[25,50,75]).tolist() for c in [0,1]]
    (args.out/"training_stats.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()
