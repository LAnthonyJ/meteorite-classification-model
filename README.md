# Meteorite Classification Model

[![Reproduce results](https://github.com/LAnthonyJ/meteorite-classification-model/actions/workflows/replay.yml/badge.svg?branch=master)](https://github.com/LAnthonyJ/meteorite-classification-model/actions/workflows/replay.yml)

Researchers screening a collection of rock photos need a short list of possible meteorites for closer examination. Our five-person team built a photo classifier for that first pass. Definitive identification still requires physical analysis.

[Model card and reproduction guide](MODEL_CARD.md) · [Screening workload](study/screening/README.md) · [Competition results](#competition-results)

![A meteorite and a terrestrial rock with similar dark grains.](docs/figures/specimens.jpg)

## Key results

- **Competition** · Our final ensemble reached **0.86046 F1** on the Stage 2 private test set. The supervised baseline scored 0.56953. [Compare submissions](#competition-results)
- **Follow-up study** · On a separate 707-photo holdout from the labeled pool, adding texture reduced false alarms but increased misses. Its estimated F1 change was **−0.0022**. [Check the paired comparison](study/README.md)

## My contributions

I proposed the 21 surface measurements, worked on the classifier head and evaluated the team's models. After the competition I tested the texture branch in isolation, grouped likely duplicate images before splitting the data and released the per-image predictions and evaluation code.

[Study protocol](study/README.md) · [Error analysis](#error-analysis) · [Run the submitted model](#reproduce-the-submission) · [Team](#team)

## Model architecture

![Meteorite 000019 in three views: original image, local grayscale variation over 15-pixel windows, and Sobel edge magnitude.](docs/figures/surface.jpg)

The center image measures the variation in brightness inside a **15 × 15** window. The right image shows where brightness changes most sharply. The scale cube lights up along with the specimen rim: the texture branch measures the whole photograph, including its background.

![A specimen photograph feeds two branches. DINOv3-L supplies 1,024 visual features and surface texture supplies 21 descriptors. A shared classifier combines them into two class scores.](docs/figures/model-flow.svg)

The original competition pipeline used the following steps.

1. **Encode the image.** DINOv3-L supplies 1,024 features. The texture extractor measures local variation at three window sizes (7, 15 and 31 pixels), giving 15 statistics. Global brightness spread, contrast, two Sobel statistics, high-frequency energy and histogram entropy add six more.
2. **Train the head.** The backbone stays frozen. The classifier maps 1,045 inputs to 512 hidden units and two outputs, with dropout 0.3. Random crops, flips, perspective and affine transforms, and random erasing vary the RGB input during training. The texture vector comes from the original photograph.
3. **Select a checkpoint.** Training uses batches of 8, AdamW with initial learning rate 0.00004, cosine decay and cross-entropy with label smoothing 0.1. After each epoch, the script sweeps validation thresholds from 0.05 to 0.95 in steps of 0.005 and keeps the head with the best meteorite-class F1. [Training implementation](train.py)

## Ablation study

![Mean F1 on the same 707 photographs for texture, vision, fusion and four views.](study/ablation.svg)

I compared the same three seeds in each arm. Both paired confidence intervals include zero. The study did not establish an F1 gain from adding texture or extra views. [Precision, recall and uncertainty](study/README.md#results)

### What did the texture measurements capture?

![Training-only distributions of brightness, local variation, global contrast and Sobel magnitude.](study/features.svg)

Median local variation was 18.3 for meteorites and 13.1 for other rocks. Lighting, backgrounds and scale cubes can all influence these measurements. Brightness is included as context. [Training quartiles](study/results/training_stats.json)

### How many photos would go to a reviewer?

I chose thresholds to find at least 99% of validation positives. On 707 holdout photos, recall was **97.20%** without texture and **97.54%** with it. Both sent about 55% of the photos to a reviewer. The paired recall interval included zero. [Inspect the thresholds, curves and uncertainty](study/screening/README.md)

In a separate 100-photo sensitivity check, only two images changed a decision after local occlusion or a 20% brightness shift. Both were meteorites. I lacked verified specimen masks, so these checks cannot rule out background effects. [See all changes](study/screening/README.md#how-stable-are-the-screening-decisions)

## Error analysis

![Two fewer false positives and three more false negatives in the first seed.](study/errors.svg)

At seed 35 the combined head corrected false alarms on **000603** and **001302**. It also missed three meteorites the image-only head caught, including **001228**. Both heads misclassified terrestrial rock **000713** and missed meteorite **001484**. In an initial screen, each missed specimen may exclude a useful candidate from review. [Inspect all 707 scores](study/results/holdout.tsv)

## Competition results

![Stage 2 competition F1 for six submitted configurations, from 0.56953 for EfficientNet-B1 to 0.86046 for the final ensemble.](docs/figures/results.png)

| Submitted configuration | Stage 2 F1 |
| --- | ---: |
| EfficientNet-B1 with a top-65 decision rule | 0.56953 |
| DINOv2 embeddings with kNN and logistic regression | 0.70198 |
| DINOv2 with retrieval over visually related examples | 0.74468 |
| Retrieval plus an RBF SVM and feature-level test-time augmentation | 0.75000 |
| DINOv2 with texture features and a stronger classifier head | 0.83236 |
| DINOv3-L, texture MLP, supplementary data, four views and ConvNeXtV2 blending | **0.86046** |

The largest step after the retrieval experiments was **0.08236 F1**, from 0.75000 to 0.83236, when both the texture inputs and classifier head changed. The course report records scores for complete submissions; it does not isolate the contribution of either change.

### Which images did the blend change?

At inference, the head predicts each specimen in four views: original, horizontal flip, vertical flip and both flips. The submission ranks images by **0.80 × mean DINOv3–texture probability + 0.15 × ConvNeXtV2 probability** and calls the highest 86 of 194 positive. The weighted value is used as a ranking score.

![Four test photographs around the cutoff. Ranks 84 and 86 were submitted as meteorites; ranks 87 and 88 as non-meteorites.](docs/figures/cutoff-examples.jpg)

Compared with ranking the DINOv3–texture scores alone, blending changed two assignments. **000120** moved from rank 87 to 84 and entered the positive set. **000070** moved from 86 to 88 and left it. The final cutoff fell between scores **0.4012** and **0.3961**. These are submitted predictions. The released score file has no per-image private labels, so it cannot establish which individual calls were correct. [Scores, ranks and submitted labels for all 194 images](docs/data/test-ranking.tsv)

<details>
<summary>Original competition training data and checkpoint selection</summary>

## Training data

![Stacked bars show the original competition data, supplementary images and pseudo-labeled test data, divided by class.](docs/figures/training-pool.png)

| Image source | Non-meteorite | Meteorite | Total |
| --- | ---: | ---: | ---: |
| Labeled competition images | 2,413 | 2,685 | 5,098 |
| Supplementary rock and meteorite images | 2,069 | 570 | 2,639 |
| Competition test images with pseudo-labels | 110 | 84 | 194 |
| **Combined pool** | **4,592** | **3,339** | **7,931** |

The original pool contains slightly more meteorites than terrestrial rocks. The supplement adds **476 quartzite, 383 marble, 369 coal, 331 limestone, 323 sandstone, 101 granite and 86 basalt images**, along with 570 meteorites. That changes the examples the classifier sees and lowers the meteorite share from 52.7% to 42.1% in the combined pool.

The training script assigns provisional labels to the 194 competition test images. It then shuffles the combined pool within each class using seed 35 and reserves 10% per class, rounded down. This gives **7,139 training images** and **792 validation images** (459 negatives and 333 positives). The validation partition can therefore contain pseudo-labels. The texture scaler also uses the combined pool before the split. Both details matter when interpreting the internal validation score. [Dataset assembly and split](train.py)

## When training stopped

![Training and validation loss across 13 epochs, alongside validation F1 at a fixed and a tuned threshold. The dotted line marks epoch 5.](docs/figures/learning-curves.png)

| Epoch | Training loss | Validation loss | F1 at 0.50 | Best validation F1 | Selected threshold for epoch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.3958 | 0.3240 | 0.92655 | 0.95152 | 0.710 |
| **5** | **0.2813** | **0.2695** | **0.96916** | **0.97910** | **0.595** |
| 13 | 0.2578 | 0.2594 | 0.97345 | 0.97751 | 0.665 |

Training loss continued to fall after epoch 5. The next eight epochs produced no higher validation F1, so early stopping retained the epoch-5 head. The archived run's best-head file matches the published checkpoint byte for byte. The **0.97910** score measures checkpoint selection on the internal split; **0.86046** is the competition result for the complete submission. [All 13 epochs](docs/data/training-history.tsv) · [Published head](checkpoints/dinov3_tex_mlp_head.pth)

</details>

## Reproduction

Run `python study/replay.py` with NumPy to verify the follow-up study without weights or a GPU. [Full experiment commands](study/README.md#reproduce)

## Reproduce the submission

Run from the repository root using the original Stage 2 competition images and submission template. Keep the template in its original order: the bundled texture cache is indexed by row, and the bundled ConvNeXtV2 scores cover these 194 image IDs.

```text
data/
├── sample_submission.csv
└── test_images/
    └── test_images/
        ├── 000001.jpg
        └── ...
```

```bash
python -m pip install -r requirements.txt
python run.py --data_path ./data --output submission.csv
```

The output has two columns, `id` and `label`. On the first run, `timm` loads the pretrained DINOv3-L backbone. For offline inference, download the backbone first and pass `--dino_weights ./pretrained/dinov3_large/model.safetensors`. [Backbone weights](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) · [Classification heads and competition caches](checkpoints/) · [Supplementary archive, access code `dn2w`](https://pan.baidu.com/s/11ZQfDjY0uJAMb_7RTkR_kQ?pwd=dn2w)

<details>
<summary><strong>Retrain the head and locate earlier experiments</strong></summary>

Set `DATA_ROOT` and `DINO_WEIGHTS` at the top of [train.py](train.py). Under the data root, provide `train_labels.csv`, `train_images/train_images/`, the test inputs shown above, and the unpacked `Dataset/` supplement. For the final blend, place the supplied [ConvNeXtV2 test scores](checkpoints/convnextv2_base_test_prob.csv) at `runs/v13_proper/convnextv2_base_frozen_head_v2/test_prob.csv` under the data root. Run on a CUDA machine:

```bash
python train.py
```

| Directory | Contents |
| --- | --- |
| [Stage 1 baseline](meteorite-identification-main/) | Training notebook, CNN models and data utilities |
| [Stage 2 analysis](meteorite-identification-stage-2/) | Distribution shift, occlusion analysis and prediction blending |
| [Training experiments](project_stage2/) | DINO, texture classifiers, ensembles and archived inference scripts |

</details>

## Limitations

The independent split groups likely duplicates by visual similarity. The source supplies no specimen IDs, so some related photos may still cross partitions. Private competition labels are unavailable. The archived 0.97910 validation F1 includes a different training pool and selection procedure. These three scores answer different questions.

## Team

STA326 Data Science Practice · Group 11 · 2026

Hangyuan Zhang · Hangnan Chen · Zhuo Cheng · Jingzhi Lin · Haoyang Pan
