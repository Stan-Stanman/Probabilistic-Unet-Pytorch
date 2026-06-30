# AMCA3D Strategy A Branch Notes

This branch contains a first implementation of a 3D probabilistic model for AMCA3D-like data.

Implemented modules:

1. `unet_blocks_3d.py`: 3D encoder and decoder blocks.
2. `unet_3d.py`: 3D U-Net backbone.
3. `probabilistic_unet_3d_strategy_a.py`: prior/posterior latent networks and Strategy A output heads.
4. `amca3d_dataset.py`: dataset loader for cube `.npz` samples.
5. `amca3d_losses.py`: occupancy, boundary, quaternion, and optional intra-grain consistency losses.
6. `amca3d_postprocess.py`: connected-components recovery and grain-wise quaternion aggregation.
7. `train_amca3d.py`: end-to-end training entrypoint.

## Strategy A outputs

By default the model predicts:

1. boundary logits
2. quaternion raw channels

Optional:

1. occupancy logits

Quaternion outputs should be normalized before orientation losses/metrics.

## Expected data format (.npz)

Required arrays:

1. `x`: [C_in, D, H, W]
2. `boundary`: [D, H, W] or [1, D, H, W]
3. `quat`: [4, D, H, W]

Optional arrays:

1. `occupancy`: [D, H, W] or [1, D, H, W]
2. `valid`: [D, H, W] or [1, D, H, W]
3. `grain_id`: [D, H, W]

## Example training command

```bash
python train_amca3d.py \
  --dataset-dir /path/to/amca3d_npz \
  --input-channels 3 \
  --filters 16,32,64,96 \
  --latent-dim 4 \
  --beta 1.0 \
  --lambda-boundary 1.0 \
  --lambda-quat 1.0 \
  --batch-size 1 \
  --epochs 50
```

Add `--use-occupancy` if occupancy supervision is available.

## Known simplifications in this first version

1. Posterior currently conditions on a single segmentation-like channel (`boundary`) for latent inference.
2. Connected-components post-processing uses scipy if available, with a simple fallback otherwise.
3. Grain-wise quaternion consistency is optional and off by default (`lambda_const=0`).

This is intended as a first runnable baseline to iterate in later updates.
