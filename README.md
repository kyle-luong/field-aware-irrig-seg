# field-aware-irrig-seg

Field-aware irrigation segmentation across U.S. states. Each pixel of a
Sentinel-2 tile is labeled `{0: non-irrigated, 1: flood, 2: sprinkler, 3: drip}`,
and the model is trained on one state and evaluated on another to measure
cross-region generalization.

Raw spectral statistics shift between regions, but the underlying field
structure does not: an irrigated parcel is a contiguous field regardless of
geography. We use precomputed field information as a transferable prior,
either as extra input channels (binary mask, boundary, within-field
distance) or as an auxiliary loss that pulls pixel predictions toward
their field's mean. The sweeps in this repo measure how much each variant
adds on top of plain RGB, multi-season, or vegetation-index inputs.

Backbones include DeepLabV3+, SegFormer, and UPerNet; the sweeps default
to DeepLabV3+ with a ResNet-50 encoder.

## Layout
```
config.yaml      defaults + named tables for splits, models, inputs, losses
train.py         train + per-state test for one config
infer.py         standalone inference on RGB-only tiles
summarize.py     collect results/*.json into a CSV
src/             library code (data, models, losses, Lightning module)
*.sbatch         SLURM launchers for each sweep
```

## Setup
Conda env with PyTorch, Lightning, segmentation-models-pytorch, rasterio,
torchmetrics. Point `data_root` and `ckpt_root` in `config.yaml` to your
environment.

## Run
A single config from the command line:
```bash
python train.py --data utah_to_co --model deeplabv3plus \
                --input rgb --loss dice_ce --run-id demo
```

Add a field-aware input or auxiliary loss:
```bash
python train.py ... --input rgb_fi
python train.py ... --mask-weight 0.2 --seg-weight 0.8
```

Sweeps under SLURM:
```bash
sbatch train_boundary.sbatch      # field-channel + consistency-loss sweep
sbatch train_mask_sweep.sbatch    # mask-loss weight sweep
sbatch train_combined_infer.sbatch  # combined-state training + inference
```

Each sbatch decodes `SLURM_ARRAY_TASK_ID` into CLI flags, so individual
configs can be rerun with `sbatch --array=<idx> <script>.sbatch`.

## Inputs
Beyond plain RGB, you can stack vegetation indices, multi-season imagery,
and/or per-field channels (a binary mask, the field boundary, and a
within-field distance map). When more than 3 channels are used, the 3 RGB
slots inherit the ImageNet weights and the rest start at zero. All weights
then train end-to-end. See `config.yaml` for the full list.

## Output
Each run writes `results/<run_id>.json` with the args used, the best
validation IoU, and per-class IoU/F1 on each test state. `summarize.py`
rolls those into `results_summary.csv` if a flat table is more convenient.
For external inference, `infer.py` writes per-tile GeoTIFF predictions plus
colorized PNGs, and a `metrics.json` when ground-truth labels are present.

## Data
14-band Sentinel-2 tiles at 224×224. Bands 1–9 are spectral; bands 10–14
are auxiliary masks that the loader skips to avoid label leakage. Labels
are uint8; the value 255 (when it appears) is treated as "ignore" in both
the loss and the metrics.
