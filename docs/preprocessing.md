# CUDA preprocessing for InstantDrive

[Home](../README.md) · [Deployment](deployment.md) · [Scene editing](editing.md) · [简体中文](preprocessing.zh-CN.md)

Convert a single Waymo Perception v1 TFRecord or the keyframes of nuScenes v1.0. Existing DriveStudio scenes and five-camera checkpoints remain readable. The raw-data path runs without a DriveStudio checkout, TensorFlow, the nuScenes devkit or a compiled InstantDrive extension.

## Inputs

Use the project's PyTorch environment and your own authorized Cityscapes SegFormer-B5 checkpoint in the original MMSeg layout (`segformer.b5.1024x1024.city.160k.pth`). Neither weights nor datasets are bundled. For Waymo, install two extra packages.

```sh
python -m pip install "protobuf>=4.25,<7" "google-crc32c>=1.5,<2"
export CUDA_VISIBLE_DEVICES=0
weights=/models/segformer.b5.1024x1024.city.160k.pth
python -m instantdrive preprocess waymo --data /datasets/segment.tfrecord \
    --scene 100 --segformer "$weights" --output data/processed
```

The Waymo scene number is an output label chosen by the caller. The converter checks TFRecord checksums, verifies a consistent context and records its original name. Each frame requires five cameras, five lasers with first returns, TOP firing poses and annotated tracks.

For nuScenes, use a root containing `samples/` and `v1.0-mini/` or `v1.0-trainval/`. The following one-time extraction reads the complete mini archive on disk but writes only the metadata and camera/LiDAR keyframes. Use a fresh destination and a trusted archive.

```sh
mkdir -p data/nuscenes_raw
tar -xzf /datasets/v1.0-mini.tgz -C data/nuscenes_raw --no-same-owner \
    --exclude='*sweeps/*' --wildcards '*/CAM_*/*.jpg' '*/LIDAR_TOP/*.bin' '*v1.0-mini/*.json'
python -m instantdrive preprocess nuscenes --data data/nuscenes_raw \
    --scene scene-0655 --segformer "$weights" --output data/processed
```

Use `--scene all` with a fresh output root to process every scene in the version with one model load and one scan of the metadata. For trainval, add `--version v1.0-trainval` and provide the corresponding extracted files. Only mini was tested. Keyframes have 2 Hz annotations. Intermediate sweeps, radar and unannotated test data are outside this path.

## Check the converted scene

Use a new destination for each sequence. The output folder contains the original JPEGs, per-frame ego poses, calibration, `lidar/*.npy` with float32 XYZ in metres, masks, tracks and `input_validation.json`. Keep the metadata in the scene directory. It identifies the camera layout, LiDAR format, dataset and frame rate. The older DriveStudio `.bin` and `.bin.gz` point records have 14 columns. Do not rename either format to the other. A Waymo v2 Parquet export requires a separate conversion.

```sh
python -c "import json,pathlib; d=pathlib.Path('data/processed/scene-0655'); m=json.loads((d/'input_validation.json').read_text(encoding='utf8')); print(m['frames'],m['images'],m['fps']); assert len(list((d/'images').glob('*.jpg')))==m['frames']*len(m['cameras'])==m['images']; assert len(list((d/'lidar').glob('*.npy')))==m['frames']"
```

Keep one scene ID in each path, for example `data/processed/scene-0655/images/`. For a smaller GPU use `--batch 2` or `--batch 1` during mask inference. Changing `--mask-width` changes segmentation detail independently of training width. Enable optional [SMPL estimation](#pedestrian-poses) with `--hmr2`.

## Train, verify and render

```sh
python -m instantdrive train --data data/processed --scene scene-0655 --profile quality --full-resolution --steps 41400 --layers \
    --output outputs/scene-0655 --verify
python -m instantdrive verify outputs/scene-0655
python -m instantdrive render outputs/scene-0655 --camera 0 1 2 3 4 5 \
    --width 960 --evaluate data/processed --detailed-metrics --no-video --output outputs/scene-0655/views
```

| Camera ID | Waymo | nuScenes |
| --- | --- | --- |
| 0 | Front | Front |
| 1 | Front left | Front left |
| 2 | Front right | Front right |
| 3 | Side left | Back left |
| 4 | Side right | Back right |
| 5 | — | Back |

The default video rate follows the dataset. Override it with `render --fps`. A trainable sequence needs a moving track with visible returns or a body prior. Pedestrians and cyclists use the existing deformable model by default.

## Pedestrian poses

Add `--hmr2 /path/to/epoch=35-step=1000000.ckpt` to either raw conversion command. Supply the original [4DHumans](https://github.com/shubham-goel/4D-Humans) HMR2 ViT-H checkpoint. Training separately requires a trusted, licensed neutral SMPL template with 6,890 vertices, 24 joints and ten shape coefficients. Check the applicable model and data terms. Only open trusted files, including generated joblib files. The converter never downloads weights.

```bash
python -m instantdrive preprocess waymo --data "$RECORD" --scene 100 --segformer "$SEGFORMER" --hmr2 "$HMR2" --pose-batch 32 -o processed
python -m instantdrive preprocess nuscenes --data "$MINI" --version v1.0-mini --scene all --segformer "$SEGFORMER" --hmr2 "$HMR2" -o processed
python -m instantdrive train --data processed --scene 100 --profile quality --smpl-model "$SMPL_NEUTRAL" -o runs/body
python -m instantdrive train --data processed --scene 100 --profile quality -o runs/deform
```

- The converter uses annotated pedestrian identities and projects each moving box with the camera exposure pose and distortion. Person pixels come from the same SegFormer pass. It chooses one view per track and timestamp using visible height, in-frame area and segmentation coverage. It requires a projected height of 40 native pixels, at least 65% of the box on screen, at least 8% person coverage and some person pixels near the center. Overlap, distant subjects and occlusion can still produce mismatches.
- JPEG decoding and association run on the CPU. CUDA samples RGB crops and runs the FP16 ViT-H encoder, scaled dot-product attention and FP32 regression head. Lower `--pose-batch` for less VRAM. Pose weights load once per command. The startup timer includes loading, the image timer includes selection, and `pose_inference_and_save_sec` covers the second image read, crops, inference and serialization.
- `humanpose/smpl.pkl` stores camera-relative rotations, median track shape, selected camera and measured-frame mask. The trainer transforms orientation once and fills gaps in the moving object's coordinates. It requires at least two measurements spanning over 0.5 m of cumulative travel to use SMPL. Remaining pedestrians and cyclists use deformable nodes when LiDAR supports them. Empty scenes produce an empty pose dictionary. Omit `--smpl-model` for the baseline on the same images. Disable `--input-cache` when using SMPL.
- `humanpose/observations.json` records native image rectangles. Sparse `humanpose/pedestrians` masks at segmentation resolution cover person pixels inside projected moving pedestrian boxes before pose selection. Missing files mean empty masks. The masks are for evaluation only. With `--joint-confidence` the trainer reads the selected observations as well as the LiDAR timestamps. Check `input_validation.json` for measured counts and the training run's `scene.json` for actual SMPLNodes.

## Training frames and extra tracks

Keep all frames by omitting `--holdout-every`. To reserve an evaluation subset add `--holdout-every 5 --holdout-offset 2` to either conversion command. For `N >= 2`, the converter removes interior frames whose original zero-based index modulo N is K. K defaults to `N // 2` and must be between 0 and N−1. The two endpoints stay in training. Empty holdouts and non-increasing timestamps are rejected.

Selection happens before track numbering, pose association, segmentation and LiDAR initialization. `split.json` stores the source scene, original frame count, `train` and `test` indices, and original timestamps in `all_us`. Images and annotations in the output start at training index 0. Keep raw data for separate evaluation. The converter saves only training frames. `render --evaluate` on this output measures training views. The retained frames have gaps, so ordinary constant-rate playback compresses time across gaps.

On nuScenes, `--include-pushables` adds independent pushable, stroller and luggage tracks. Regenerate any manual [cart labels](smpl-residual.md) for the exact output scene and split. This option is unavailable on Waymo.

## Processing and timing

- CPU workers read the raw records, decode the images, project annotated boxes and encode masks. JPEG bytes are copied without recompression. CUDA transforms nuScenes returns into the LiDAR-time ego frame. For Waymo it converts range images and compensates the TOP sensor's motion at each firing.
- SegFormer-B5 runs in FP16 batches using PyTorch attention. The decoder folds its fixed affine maps and normalization before upsampling. Its class map supplies sky pixels and refines projected moving regions for vehicles and people. Waymo uses object speed over 1 m/s for mask gating. nuScenes uses the loader's cumulative motion threshold. Box annotations remain at keyframe time.
- The default mask inference width is 1280 on Waymo and 960 on nuScenes. The height follows the aspect ratio rounded to a multiple of 32. PNG masks are resized back to the native image size. This single-scale inference differs from the legacy sliding-window pipeline. Lower `--batch` from 12 for less GPU memory or lower `--mask-width` in multiples of 32 for speed. Tune `--workers` for CPU and storage bandwidth.
- Each scene is built in a temporary sibling folder and published when complete. Existing scene folders are refused. The scene includes calibration, ego poses, JPEGs, sky masks, dynamic and human masks, instance tracks, compact `lidar/NNN.npy` arrays of float32 ego-frame XYZ in metres, and `input_validation.json`. The legacy 14-column LiDAR attributes such as flow and ground labels are omitted. Use this checkout to read compact scenes.
- nuScenes stores OpenCV camera-to-global transforms at each actual camera exposure in `camera_poses.npy`. Training uses the first LiDAR ego pose as the common origin and retains rear-facing points. All cameras use their original calibration.
- Use shell `time` around the complete preprocessing command to include process startup and shutdown. The internal per-scene timer stops after all mask writes and CUDA synchronization, before final JSON serialization and directory publication. In an all-scene run the first scene includes startup and indexing. Archive extraction, training input projection, training, verification and video export are separate costs.
