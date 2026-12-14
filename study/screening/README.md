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

## Reproduce

Run `python study/screen.py` to check the original split, all six thresholds and paired differences from the published [validation scores](validation.tsv), [holdout predictions](../results/holdout.tsv) and [summary](summary.json). Only NumPy is required. The per-seed columns in the summary are ordered as false alarms, misses, recall, false positive rate and fraction flagged.

For a full refit, follow the [feature preparation guide](../README.md#reproduce) first. The commands below keep the fitted heads and scaler in a private work directory.

```sh
python study/train_heads.py work runs/heads --export-heads
python study/screen.py --heads runs/heads --features work/features.npz --root runs/screening
```

The export rejects any change to the original holdout scores. The repeat run reproduced the published probabilities byte for byte. The [plot script](../plot_screen.py) reads the public results. No model weights are needed to regenerate the chart.
