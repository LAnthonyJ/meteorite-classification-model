"""Recompute paired metrics from the released scores. Requires NumPy only."""
import csv
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent/"results"
SEEDS=(35,137,811)


def compute(root=HERE):
    def rows(name):
        with (root/name).open(encoding="utf8") as f:
            return list(csv.DictReader(f,delimiter="\t"))
    parts=rows("partition.tsv")
    groups={r["group"]:r["partition"] for r in parts}
    assert len(parts)==len({r["id"] for r in parts})==5098
    assert all(groups[r["group"]]==r["partition"] for r in parts)
    holdout=rows("holdout.tsv")
    for row,test in zip([r for r in parts if r["partition"]=="test"],holdout,strict=True):
        assert all(row[k]==test[k] for k in ("id","label","group"))
    y=np.array([int(r["label"]) for r in holdout])
    u,idx=np.unique([r["group"] for r in holdout],return_inverse=True)
    cuts=json.loads((root/"decisions.json").read_text())
    confusions={}
    predictions={}
    for arm in "ABCD":
        bins=[]
        for seed in SEEDS:
            key=f"{arm}-{seed}"
            prob=np.array([float(r[key]) for r in holdout])
            assert np.all((0<=prob)&(prob<=1))
            pred=prob>=cuts[key]["cut"]
            predictions[key]=pred
            bins.append(np.bincount(4*idx+2*y+pred,minlength=4*len(u)).reshape(-1,4))
        confusions[arm]=np.array(bins)
    def metrics(m):
        tn,fp,fn,tp=np.moveaxis(m,-1,0)
        return np.stack([2*tp/(2*tp+fp+fn),tp/(tp+fp),tp/(tp+fn)],axis=-1)
    stats={}; samples={k:[] for k in confusions}
    rng=np.random.default_rng(35)
    for _ in range(100):
        pick=rng.integers(len(u),size=(100,len(u)))
        for arm,counts in confusions.items():
            m=counts[:,pick,:].sum(axis=2)
            samples[arm].extend(metrics(m)[:,:,0].mean(axis=0))
    for arm,counts in confusions.items():
        by_seed=counts.sum(axis=1)
        stats[arm]=dict(mean=metrics(by_seed).mean(axis=0).tolist(),
                         per_seed=metrics(by_seed).tolist(),confusion=by_seed.tolist())
    for a,b in [("C","B"),("D","C")]:
        delta=np.subtract(samples[a],samples[b])
        stats[a+"-"+b]=[stats[a]["mean"][0]-stats[b]["mean"][0],*np.percentile(delta,[2.5,97.5]).tolist()]
    return stats,holdout,predictions


if __name__=="__main__":
    result,_,_=compute()
    for arm in "ABCD":
        print(arm,np.round(result[arm]["mean"],5),result[arm]["confusion"])
    for label in ("C-B","D-C"):
        print(label,np.round(result[label],6))
    file=HERE/"metrics.json"
    if file.exists():
        expected=json.loads(file.read_text())
        for key,value in result.items():
            if isinstance(value,dict):
                for metric in value:
                    np.testing.assert_allclose(value[metric],expected[key][metric],atol=1e-9)
            else:
                np.testing.assert_allclose(value,expected[key],atol=1e-9)
    else:
        file.write_text(json.dumps(result,indent=2)+"\n")
