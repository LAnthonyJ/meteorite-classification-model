# Meteorite photo screening

Researchers can use this prototype to shortlist rock photos for physical inspection. A score never authenticates a specimen.

| Version | Inputs and decision | Evidence |
|---|---|---|
| Five-person competition submission | DINOv3-L, 21 texture descriptors and a ConvNeXtV2 blend. The top 86 of 194 photos were flagged. | [Private test and training history](README.md#competition-results) |
| Controlled ablation | Frozen DINOv3-L and a small classifier, with separate texture and view controls. Thresholds maximize validation F1. | [Four configurations](study/README.md) |
| Screening analysis | Two previously fitted classifiers. Each cutoff targets at least 99% validation recall. | [Workload and misses](study/screening/README.md) |

## Training data and role

The competition run used supplemental photos and provisional labels. I proposed the texture descriptors and helped optimize the classifier. In the follow-up I used only 5,098 originally labeled photos. I kept visual similarity groups together, fitted scaling on training data, and used the same three seeds across arms.

## Limits

- Photographs alone cannot establish origin or composition. Collection sites, lighting, framing and scale markers may affect predictions.
- The original data has no specimen identifiers. A visually grouped split can still contain related specimens and may merge unrelated rocks.
- These are retrospective results on a competition collection. The target recall did not transfer unchanged. A field deployment would require new specimen-level labels, representative prevalence and expert review.

## Reproduce the published results

Install Python 3.11 and run these commands in the repository root. No weights or source photos are needed.

```sh
python -m pip install -r requirements-replay.txt
python study/replay.py
python study/screen.py
python -m unittest discover -s checks
```

Full reproduction has separate [feature extraction and head fitting](study/README.md#reproduce), [screening commands](study/screening/README.md) and [competition inference](README.md#reproduce-the-submission). Obtain the original data and encoder under their applicable terms.


## Research environments

Use separate Python 3.13 environments for the [CUDA encoder](study/requirements-gpu.txt) and [CPU training and image perturbations](study/requirements-cpu.txt).
