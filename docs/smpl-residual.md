# Pedestrian motion and independent carts

[Home](../README.md) · [中文](smpl-residual.zh-CN.md) · [Raw conversion](preprocessing.md) · [Editing](editing.md)

All options below are off by default. Standard training learns free deformations for pedestrians and cyclists. To try a single change, use the same training frames, resolution, seed and profile, with a fresh output directory for each fit. Never load untrusted model checkpoints or pickle files. Obtain and retain licensed assets separately.

## Choose a motion model

| Add to `train` in order | Effect |
| --- | --- |
| `--smpl-model "$SMPL"` | Use skinning on eligible pedestrians with locally measured poses |
| `--smpl-residual-knots 32` | Learn a displacement in the actor coordinate system after skinning |
| `--smpl-adaptive` | Use a smaller grid and adapt its support to each actor, with CUDA temporal smoothing |
| `--joint-confidence` | Weight the smoothing using visibility, articulation and skinning weights |

Set `MINI` to an extracted nuScenes mini root, `SEGFORMER` and `HMR2` to the authorized segmentation and ViT-H checkpoints, and `SMPL` to the trusted neutral template. Use separate directories for `PROCESSED`, `RUN` and `CART_RUN`. The following example requires no manual labels.

```bash
python -m instantdrive preprocess nuscenes --data "$MINI" --scene scene-0553 \
  --version v1.0-mini --segformer "$SEGFORMER" --hmr2 "$HMR2" --pose-batch 32 \
  --holdout-every 5 --holdout-offset 2 --include-pushables -o "$PROCESSED"

python -m instantdrive train --data "$PROCESSED" --scene scene-0553 \
  --profile quality --steps 41400 --seed 0 --workers 32 --decode fast \
  --smpl-model "$SMPL" --smpl-residual-knots 32 --smpl-adaptive \
  --joint-confidence --rigid-accessories --layers --verify -o "$RUN"
python -m instantdrive verify "$RUN/model.pt"
```

For Waymo use the [TFRecord command](preprocessing.md#pedestrian-poses) with the same split flags. Omit `--include-pushables` and `--rigid-accessories`. The converter selects one qualifying camera per pedestrian and training timestamp. SMPL needs at least two valid poses and over 0.5 m of cumulative travel at those times. Other supported people fall back to free deformation. Disable `--input-cache` with either SMPL or rigid accessories.

The example reserves the interior source indices 2, 7, 12, … before track numbering, masks, pose selection and point initialization. `split.json` maps contiguous training indices to original indices. Omit both holdout flags to keep every frame. `render --evaluate` on the output measures training views only. Default `quality` includes 649 reduced-resolution updates. Add `--full-resolution` for 960 px from the first update.

## Read the motion results

Each eligible pedestrian uses 6,890 vertices and 24 joints. An optional local XYZ displacement is added after skinning, before the world trajectory. Updates start at zero and clamp the displacement norm to 0.18 m. The grid has 2–128 knots, at most the number of frames. Zero disables offsets. The regular grid at 32 knots takes about 10.09 MiB per person during training and 2.52 MiB in the checkpoint. The actor point count stays fixed.

In adaptive mode the knot argument is a cap. `--residual-velocity` and `--residual-acceleration` weight first and second differences. Defaults are 0.0015 and 0.0005, with valid ranges 0–0.05 and 0–0.02. Joint weighting uses selected rectangles and pixel support in `humanpose/observations.json` and LiDAR times in `input_validation.json`. It estimates motion from consecutive measured poses only. It rejects duplicate selected observations, stale measured-frame masks and non-increasing timestamps. The visibility score is a heuristic. In an exploratory single-seed comparison the training-to-held-out pedestrian PSNR gap widened on all 18 scenes with usable pedestrian metrics. Evaluate on held-out data before enabling it for a new project.

Inspect `train.json` for `smpl_residual`, adapted grids, the number of updated vertex/knot pairs and optional `joint_gain`. Saved grids use `instantdrive-smpl-residual-1`. Old models and fits without a residual use `instantdrive-1`. Keep the complete layers folder and its deformation NPZ files. A compatible renderer can replay the motion without the training data or a separate template.

## Track a pushable

`--include-pushables` in nuScenes conversion registers annotated pushable/pullable objects, strollers and luggage as separate tracks. At training time they are rigid. Ordinarily a track needs over 0.5 m of planar motion. `--rigid-accessories` also retains parked tracks and interpolates short local LiDAR edges within the point budget. Tracks still need at least two annotated timestamps and usable LiDAR. No manual points are needed for this step.

## Add cart constraints

This experiment targets one small rigid cart per six-camera scene. For geometry and silhouette supervision together, set `LABELS` to a local JSON file for this exact split. If `--cart-labels` is omitted the trainer looks for `cart_labels.json` in the processed scene folder. Body options are independent.

```bash
python -m instantdrive train --data "$PROCESSED" --scene scene-0553 \
  --profile turbo960 --steps 41400 --rigid-accessories \
  --cart-supervision both --cart-labels "$LABELS" --layers --verify -o "$CART_RUN"
python -m instantdrive verify "$CART_RUN/model.pt"
```

- `geometry` triangulates the landmarks in object coordinates and replaces 369 interpolated samples with anchors. The raw returns are protected. Use well-separated observations. This prior assumes the annotated cart shape and rejects anchors beyond 0.8 m along any local axis.
- `silhouette` fits projected opacity to a contour mask. Use it alone when too few interpolated points are available. `both` enables both constraints. Check `cart_supervision` in `train.json` for the track ID, observation indices, update count and applicable diagnostics. A thin frame, wheels or a poorly observed side can still look incomplete.

### Landmark JSON

The synthetic example illustrates the schema only. Do not apply these coordinates to real data. `scene` is the processed scene name and `track_id` is its numeric Pushable ID. `train_indices` is the entire `split.json` train array, or all frame numbers starting at 0 without a split. Supply at least two distinct training frames. Each `frame` indexes `train_indices`, so frame 2 below means original frame 3. Use one camera index 0–5 per frame.

```json
{
  "format": "instantdrive-cart-1",
  "scene": "scene-0001",
  "track_id": 9,
  "train_indices": [0, 1, 3, 4],
  "observations": [
    {"frame": 0, "camera": 0, "points": [[60,45],[88,47],[67,67],[111,71],[71,114],[106,119],[70,130],[95,132],[126,130],[67,68],[108,71],[105,109],[72,107]]},
    {"frame": 2, "camera": 1, "points": [[58,45],[85,48],[66,65],[111,72],[70,112],[108,117],[70,130],[96,134],[128,128],[65,66],[110,72],[108,108],[71,105]]}
  ]
}
```

Project the cart origin into the **native** image with the exposure pose and calibration. Truncate each projected coordinate toward zero and subtract 100 to get the top left of a 200 × 200 crop. Record 13 finite [x, y] pairs in that crop with both coordinates in [0, 200). Use the same physical order across frames. Mark two grips, two rim ends, two lower corners, two large wheel centers, the small wheel center, then four corners around the opaque load in perimeter order. Do not use the resized training image. Keep labels and derived scenes private.

## Check an edit

Read the cart `ID` and a visible `FRAME` and `CAM` from `layers/actors.csv` and the observations. Select a valid combination for this split.

```bash
python -m instantdrive render "$CART_RUN/layers" --only "$ID" --frames "$FRAME" \
  --camera "$CAM" --images --no-video -o "$CART_RUN/isolated"
python -m instantdrive render "$CART_RUN/layers" --move "$ID" 0 0.5 0 --frames "$FRAME" \
  --camera "$CAM" --images --no-video -o "$CART_RUN/moved"
```

The second command moves the cart by 0.5 m along scene Y. The pedestrian and the background retain their coordinates. Use `--hide "$ID"` to inspect the occluded region in a separate output directory. Moving a foreground track can expose previously unseen surfaces.
