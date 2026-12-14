# How much work does a high-recall screen leave?

I set a recall target before comparing two heads from the original ablation. For each seed I used the highest cutoff that still found at least 99% of the 423 validation positives. With an inclusive threshold this is the fifth-lowest positive score. I applied those six cutoffs unchanged to the same 707 holdout photos. This is a retrospective analysis of an already examined split.

![Three precision-recall curves per arm and review workload for 707 holdout photos.](review.svg)

| Mean across seeds | False alarms | Misses | Recall | False positive rate | Sent for review |
|---|---:|---:|---:|---:|---:|
| DINOv3 | 4.00 | 11.00 | 97.20% | 1.27% | 54.60% |
| DINOv3 and texture | 4.00 | 9.67 | 97.54% | 1.27% | 54.79% |

## What changed?

The recall difference was +0.34 percentage points, with a 95% interval from −0.92 to +1.79 points. The two heads made the same false alarms at these thresholds. The review share changed by +0.19 points, with an interval from −0.51 to +0.99 points. I resampled whole holdout groups 10,000 times with seed 35, pairing every draw across models and averaging the three seeds before aggregation.

Neither arm met the 99% goal on the holdout. At the [original F1-selected cutoffs](../README.md), adding texture instead reduced false alarms and increased misses. The screening comparison illustrates why a validation target needs independent confirmation. Review load depends on the proportion of actual meteorites, which was 393/707 here.

## How stable are the screening decisions?

I sampled 50 meteorite and 50 non-meteorite photos from **100 distinct similarity groups** without using model predictions (seed 35). I first checked the input pipeline on six validation photos. I could not verify specimen or scale-marker masks. I therefore compared equal-area occlusion at two positions and a uniform brightness change. A patch near an edge can cover a specimen. A center patch can cover background. These results measure sensitivity to image changes and cannot isolate reliance on the background.

![Changed decisions on the same 100 photos for four controlled image changes.](changes.svg)

Each cell is the mean number of decisions that switched per 100 photos, across three seeds. I compare each transformed image with its own freshly encoded original, using the same previously locked cutoffs.

| Change | DINOv3 | DINOv3 and texture |
|---|---:|---:|
| Center patch | 0.33 | 1.00 |
| Edge patch | 0.33 | 0.00 |
| Brightness × 0.8 | 0.00 | 0.00 |
| Brightness × 1.2 | 0.67 | 0.33 |

Both patches use the same neutral color and a side length equal to a quarter of the shorter image dimension, rounded down. A deterministic hash picks one of four edge locations on the visible square. I apply every change before recomputing both the encoder features and the 21 texture measurements. [All 500 sets of scores](sensitivity.tsv) include group IDs, true labels and the cosine agreement between the original encoding and the previous cache.

### Examples to inspect

Only two photos changed a decision in any of the four perturbations. Both were labeled meteorites. The six predictions per photo come from two configurations and three seeds. They are correlated and should not be counted as independent specimens.

| Photo | Perturbation | Positive decisions before → after, out of six |
|---|---|---:|
| 002457.jpg | Center patch | 2 → 6 |
| 002457.jpg | Edge patch | 2 → 3 |
| 002457.jpg | Brightness × 1.2 | 2 → 4 |
| 003599.jpg | Brightness × 1.2 | 6 → 5 |

The center patch made the first meteorite easier to detect. Increasing brightness caused a new miss on the second. None of the sampled terrestrial rocks crossed a decision threshold. The unmodified photos produced the same decisions as the original cache in all 600 comparisons.

There is no independent collection in this comparison. A new evaluation with actual specimen identifiers and validated masks would be needed before using this evidence to attribute a prediction to rock texture or context.

## Reproduce

Run `python study/screen.py` to check the original split, all six thresholds and paired differences from the published [validation scores](validation.tsv), [holdout predictions](../results/holdout.tsv) and [summary](summary.json). Only NumPy is required. The per-seed columns in the summary are ordered as false alarms, misses, recall, false positive rate and fraction flagged.

For a full refit, follow the [feature preparation guide](../README.md#reproduce) first. The commands below keep the fitted heads and scaler in a private work directory.

```sh
python study/train_heads.py work runs/heads --export-heads
python study/screen.py --heads runs/heads --features work/features.npz --root runs/screening
```

The export rejects any change to the original holdout scores. The repeat run reproduced the published probabilities byte for byte. The [plot script](../plot_screen.py) reads the public results. No model weights are needed to regenerate the chart.

### Repeat the perturbations

Use the [CPU study environment](../requirements-cpu.txt). The original images and matching DINOv3 weights are required for this step only. Use a new output folder for a new set of inputs.

```sh
python study/sensitivity.py --images data/train_images/train_images --weights pretrained/model.safetensors --features work/features.npz --heads runs/heads --out runs/perturb
python study/screen.py --root runs/screening --perturb runs/perturb
```
