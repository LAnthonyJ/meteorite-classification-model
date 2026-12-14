"""Choose a recall floor on validation data and audit released screening decisions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent/'results'
KEYS=[f'{arm}-{seed}' for arm in 'BC' for seed in (35,137,811)]
def read(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f,delimiter='\t'))
def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def export(heads,features,out):
    out.mkdir(exist_ok=True,parents=True)
    d=np.load(features)
    val=np.load(heads/'validation.npz')
    assert read(heads/'holdout.tsv')==read(ROOT/'holdout.tsv')
    assert np.array_equal(val['ix'],np.where(d['split']=='val')[0])
    rows=[dict(id=d['ids'][i],group=d['g'][i],label=d['y'][i],**{k:float(val[k][j]) for k in KEYS})
          for j,i in enumerate(val['ix'])]
    write(out/'validation.tsv',rows)
def scores(rows):
    s=np.array([[float(r[k]) for r in rows] for k in KEYS])
    assert np.all((0<=s)&(s<=1))
    return s
def labels(rows):
    return np.array([int(r['label']) for r in rows],dtype=bool)
def thresholds(rows):
    # The highest inclusive cutoff meeting 99% sensitivity is an order statistic.
    y=labels(rows)
    assert y.sum()==423
    return np.sort(scores(rows)[:,y],axis=1)[:,int(y.sum())//100]
def measures(rows,cuts):
    y=labels(rows)
    hits=scores(rows)>=cuts[:,None]
    results=[]
    for active in hits:
        fp=int((active&~y).sum());fn=int((~active&y).sum())
        results.append([fp,fn,1-fn/y.sum(),fp/(~y).sum(),active.mean()])
    return np.array(results).reshape(2,3,5)
def replay(root):
    val=read(root/'validation.tsv')
    test=read(ROOT/'holdout.tsv')
    split=read(ROOT/'partition.tsv')
    assert len(val)==775 and len(test)==707
    for part,rows in [('val',val),('test',test)]:
        assert [(r['id'],r['group'],r['label']) for r in rows]==[(r['id'],r['group'],r['label']) for r in split if r['partition']==part]
    assert set(r['group'] for r in val).isdisjoint(r['group'] for r in test)
    cut=thresholds(val)
    assert np.all(measures(val,cut)[:,:,2]>=.99)
    result=measures(test,cut)
    print('cutoffs',dict(zip(KEYS,cut.round(6).tolist())))
    print('FP, FN, recall, FPR, review fraction (B then C)');print(result.mean(axis=1))
    y=labels(test)
    diff=(scores(test)>=cut[:,None]).reshape(2,3,-1).mean(axis=1)
    diff=diff[1]-diff[0]
    groups,index=np.unique([r['group'] for r in test],return_inverse=True)
    rows=np.stack([np.bincount(index,weights=v) for v in [diff*y,diff*~y,diff,y,~y]],axis=1)
    rng=np.random.default_rng(35);boot=[]
    for _ in range(100):
        draws=rng.integers(0,len(groups),size=(100,len(groups)))
        a,b,c,d,e=rows[draws].sum(axis=1).T
        boot.extend(np.stack([a/d,b/e,c/(d+e)],axis=1))
    interval=np.percentile(boot,[2.5,97.5],axis=0).T
    print('C minus B group intervals (recall, FPR, review)',interval)
    return dict(cuts=cut.tolist(),per_seed=result.tolist(),interval=interval.tolist())
def perturb(root,cut):
    test={r['id']:r for r in read(ROOT/'holdout.tsv')}
    rows=read(root/'sensitivity.tsv')
    assert len(rows)==500 and min(float(r['cosine']) for r in rows)>.999
    out={}
    for mode in ['original','center','edge','dim','bright']:
        items=[r for r in rows if r['mode']==mode]
        assert len({r['group'] for r in items})==len(items)==100 and labels(items).sum()==50
        assert all(test[r['id']][k]==r[k] for r in items for k in ('label','group'))
        if mode=='original':base=items
        assert [r['id'] for r in items]==[r['id'] for r in base]
        delta=(scores(items)>=cut[:,None])!=(scores(base)>=cut[:,None])
        out[mode]=dict(changed=delta.sum(axis=1).reshape(2,3).tolist(),
                       errors=measures(items,cut)[:,:,:2].tolist())
        print(mode,'flips',delta.sum(axis=1).reshape(2,3).mean(axis=1),'FP FN',measures(items,cut)[:,:,:2].mean(axis=1).tolist())
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).with_name('screening'))
    p.add_argument('--heads',type=Path)
    p.add_argument('--features',type=Path)
    p.add_argument('--perturb',type=Path)
    a=p.parse_args()
    if a.heads:export(a.heads,a.features,a.root)
    if a.perturb:
        rows=[r for path in sorted(a.perturb.glob('test-*.tsv')) for r in read(path)]
        assert len(rows)==500
        write(a.root/'sensitivity.tsv',rows)
    stats=replay(a.root)
    if (a.root/'sensitivity.tsv').exists():
        stats['perturbations']=perturb(a.root,np.array(stats['cuts']))
    dest=a.root/'summary.json'
    if a.heads or a.perturb:dest.write_text(json.dumps(stats,indent=2)+'\n')
    else:
        prev=json.loads(dest.read_text())
        assert set(stats)==set(prev)
        for key,value in stats.items():
            if isinstance(value,dict): assert value==prev[key]
            else:np.testing.assert_allclose(value,prev[key],rtol=0,atol=1e-10)
if __name__=='__main__':main()
