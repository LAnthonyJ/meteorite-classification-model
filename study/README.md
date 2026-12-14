# Can surface measurements improve screening?

We can answer this question more directly by holding the classifier fixed. I compared texture, an image encoder and their combination on the same photos. The original competition had a different test distribution, training pool and decision rule.

## Protocol

I used the 5,098 original labeled photos. No supplemental data, competition test photos, pseudo-labels, selected positive count or ConvNeXt scores entered this study. The encoder is a frozen DINOv3-L. A retrospective split of previously available training data measures within-pool performance, with no claim of external validation.

The training table contains image IDs and labels, with no specimen identifiers. I grouped connected components of equal decoded pixels, 63-bit DCT hashes within four bits, or image embeddings with cosine similarity at least 0.985. These are proxies. They can miss alternate views or group different rocks. The largest component has 222 photos. I found **56 extra copies** by pixel identity. All detected groups stay in one partition.

| Partition | Other rocks | Meteorites | Total |
|---|---:|---:|---:|
| Train | 1,747 | 1,869 | 3,616 |
| Validation | 352 | 423 | 775 |
| Holdout | 314 | 393 | 707 |

The split uses 20 stratified group folds with seed 35. Folds 0–2 are held out and 3–5 are for validation. I fitted the robust scaler on training texture measurements only. For the image-only control I replaced the 21 texture inputs with zeros, keeping the same head dimension, initialization and example order as the combined head. This padding also affects LayerNorm. The texture-only arm uses its native 21 dimensions.

Each head uses LayerNorm, a 512-unit hidden layer, GELU, 0.3 dropout and two logits. AdamW uses a fixed 0.00004 learning rate, 0.02 weight decay and batch size 8. Label smoothing is 0.1. I selected the highest validation F1 over up to 20 epochs with patience 8 and a threshold grid of 0.05 to 0.95 in steps of 0.01. Ties keep the first value. Arm D reuses C's checkpoint and averages four probabilities with a separate validation threshold. The texture vector stays fixed under the flips.

## Results

| Arm | Positive-class F1 | Precision | Recall |
|---|---:|---:|---:|
| A · Texture | 0.7903 | 0.7268 | 0.8668 |
| B · DINOv3 | **0.9882** | 0.9840 | **0.9924** |
| C · Both inputs | 0.9859 | **0.9897** | 0.9822 |
| D · Both + four views | 0.9838 | 0.9872 | 0.9805 |

The scores average seeds 35, 137 and 811. For each of 10,000 paired bootstrap replicates I resampled holdout groups with replacement, using the same draw across arms and seeds. Percentile intervals describe group sampling variability conditional on these trained heads. They exclude split selection and training uncertainty beyond the three seeds.

| Paired F1 change | Estimate | 95% interval |
|---|---:|---:|
| Add texture · C − B | −0.00223 | [−0.00764, +0.00324] |
| Add views · D − C | −0.00212 | [−0.00710, +0.00137] |

Both intervals include zero. For a screening workflow that prioritizes finding possible meteorites, the image-only arm had the highest observed recall. A future field trial would need independent specimens, known collection sites and a threshold chosen against a target miss rate.

[Group audit](results/partition.json) · [Split](results/partition.tsv) · [Locked choices](results/decisions.json) · [Predictions](results/holdout.tsv) · [Seed metrics](results/metrics.json)

## Reproduce

From the repository root, `python study/replay.py` checks every published holdout ID, split isolation, seed-level scores, confusion matrices and paired intervals. Only NumPy is required. Matrices are stored as TN, FP, FN, TP for each seed. `python study/figures.py` regenerates the figures.

To train from scratch, supply the original labels and photos and obtain the DINOv3-L weights under their original terms. The experiment used Python 3.13, timm 1.0.26, PyTorch 2.7.1 + torchvision 0.22.1 for CUDA inference, CPU PyTorch 2.9.0 for the heads, Pillow 11.3, OpenCV 4.13, NumPy 2.3.3, SciPy 1.16.3 and scikit-learn 1.7.2. Use the two matching PyTorch environments for encoding and training, respectively.

```sh
python study/encode.py --labels data/train_labels.csv --images data/train_images/train_images --weights pretrained/model.safetensors --out original.npz
python study/prepare.py --labels data/train_labels.csv --images data/train_images/train_images --cache original.npz --out work
python study/encode.py --features work/features.npz --images data/train_images/train_images --weights pretrained/model.safetensors --out work/tta.npz
python study/train_heads.py work reproduced
```

For this run I reused the archived single-view matrix in training CSV order, checked all 5,098 labels and re-encoded 32 evenly spaced rows. Minimum cosine agreement exceeded 0.99999. The old matrix did not record filenames, so this is a spot check. Fresh caches include filenames. I recomputed all texture descriptors and the three additional views on validation and holdout photos. Weight SHA-256 is `45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941`. Tiny device differences can change borderline predictions. The released split and scores are the reference for exact replay.
