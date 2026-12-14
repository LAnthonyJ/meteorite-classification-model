"""Prepare a group-disjoint split of the original competition training images."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from texture import compute_texture_features


def measure(file):
    with Image.open(file) as im:
        im = im.convert("RGB")
        gray = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
        low = cv2.dct(gray.astype(np.float32))[:8, :8].reshape(-1)[1:]
        return (hashlib.sha256(im.tobytes()).hexdigest(), low > np.median(low),
                compute_texture_features(im), float(gray.mean()))


def groups_for(rows, digests, hashes, features, metadata=None):
    parent = list(range(len(rows)))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def merge(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)
    for keys in (digests, metadata or []):
        seen = {}
        for i, key in enumerate(keys):
            if key:
                merge(i, seen.setdefault(key, i))
    visual = normalize(features)
    counts = [0, 0]
    for start in range(0, len(rows), 128):
        near = cdist(hashes[start:start+128], hashes, "hamming") <= 4 / 63
        similar = visual[start:start+128] @ visual.T >= .985
        for i, j in zip(*np.where(near | similar)):
            if start+i < j:
                counts[0] += int(near[i,j])
                counts[1] += int(similar[i,j])
                merge(start+i, j)
    return np.array([root(i) for i in range(len(rows))]), counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("images","labels","cache","out"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with args.labels.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    assert len(set(ids)) == len(rows) == 5098 and y.sum() == 2685
    data = np.load(args.cache, allow_pickle=False)
    x = data["train_dino"]
    assert x.shape == (len(rows),1024) and np.isfinite(x).all()
    assert np.array_equal(data["train_y"].ravel(), y)
    if "ids" in data:
        assert np.array_equal(data["ids"],ids)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        digests, hashes, texture, brightness = zip(*pool.map(measure,[args.images/i for i in ids]))
    meta = [r.get("specimen_id","") for r in rows]
    groups, counts = groups_for(rows, digests, np.array(hashes), x, meta)
    fold = np.zeros(len(rows),dtype=int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(20,shuffle=True,random_state=35).split(x,y,groups)):
        fold[te]=k
    split = np.where(fold < 3, "test", np.where(fold < 6, "val","train"))
    assert all(len(set(split[groups==g]))==1 for g in set(groups))
    report = dict(images=len(rows), exact_duplicates=len(rows)-len(set(digests)),
                  phash_links=counts[0], embedding_links=counts[1], groups=len(set(groups)),
                  with_specimen_id=sum(bool(i) for i in meta), largest_group=int(np.bincount(groups).max()),
                  source_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest())
    for subset in ["train","val","test"]:
        report[subset]=np.bincount(y[split==subset]).tolist()
    print(report,flush=True)
    with (args.out/"partition.tsv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["id","group","partition","label"])
        w.writerows(zip(ids,groups,split,y))
    (args.out/"partition.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez(args.out/"features.npz",ids=ids,x=x,t=texture,brightness=brightness,y=y,g=groups,split=split)


if __name__ == "__main__":
    main()
