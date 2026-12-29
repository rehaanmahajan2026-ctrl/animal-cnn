# Small Enough: offline animal filter for a farm camera
Given one frame, decide: **skip** (familiar animal) or **record and alert** (unfamiliar or unsure).

## Classes and data
- Familiar (9): buffalo, cat, chicken, cow, dog, goat, horse, pig, sheep
- Unfamiliar, test only (2): camel, donkey
- Source: [iNaturalist](https://www.inaturalist.org) through its [API](https://api.inaturalist.org/v1/docs/), licences CC0 / CC-BY / CC-BY-NC.
  Per-image URL, licence and attribution are in `data/manifest.csv` (CC-BY-NC is non-commercial only).
- At least 200 distinct images per familiar class before augmentation; split by photographer.

## Setup
    pip install -r requirements.txt
Train: open `notebook.ipynb` and run all cells (internet needed to download data and pretrained weights).

## Inference (offline, CPU)
    python inference.py path/to/image.jpg
Output:

    {"image": "...", "prediction": "cow" or "unfamiliar", "confidence": 0.0-1.0, "decision": "skip" or "record"}

## Method
- Baseline: 4-layer CNN. Then one change per run: BatchNorm, augmentation, depthwise-separable residual network,
  pretrained MobileNetV3-Small 0.5 fine-tuning.
- Input 128x128. Temperature scaling and the record threshold use validation data only.
- Record when calibrated confidence is below the threshold. The threshold targets 10% unnecessary recordings on validation.
- MACs count convolution and linear layers.

## Results
<!-- RESULTS -->
Not generated yet: run the notebook.
<!-- /RESULTS -->

## Mistake analysis
Write after viewing the two mistake figures.
- Familiar animal recorded: _to be completed_
- Unfamiliar animal missed: _to be completed_
- Confused images: _to be completed_

## Limitations
- Softmax confidence is a weak novelty detector: a lookalike (donkey vs horse) can score high.
- The pretrained backbone learned from ImageNet, which contains camels and other animals; camel and donkey images
  were not used in this project's training or threshold tuning.
- iNaturalist photos are mostly daytime and hand-held, unlike a fixed night camera.
