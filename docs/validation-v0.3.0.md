# InstantDrive v0.3.0 matched reconstruction results

[Home](../README.md) · [Deployment](deployment.md) · [Editing](editing.md) · [Contributor fix](contributor-overflow.md) · [简体中文](validation-v0.3.0.zh-CN.md)

[4090 CSV](benchmarks/v0.3.0/rtx4090.csv) · [Summary script](../tools/compare_v030.py) · [Baseline repeats](benchmarks/v0.3.0/repeatability.csv)

## Main findings

With matched hardware, profiles, update counts and observations, training time changed by -1.41% across the 18 Waymo pairs and -7.21% across the 30 nuScenes pairs. Mean RGB PSNR changed by -0.0132 and -0.0116 dB respectively. Results vary by scene. These are observed-view comparisons. They do not demonstrate statistical equivalence or quantify novel-view quality.

| Group | Pairs | Old s | New s | Time | Δ PSNR | Δ dynamic | Δ static | Δ human | Δ SSIM-Y | Δ LPIPS | Δ depth MAE m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4090 Waymo | 18 | 21.225 | 20.925 | -1.41% | -0.0132 | +0.0175 | -0.0163 | -0.0137 | -0.000022 | +0.000120 | +0.00187 |
| 4090 nuScenes | 30 | 48.751 | 45.236 | -7.21% | -0.0116 | -0.0084 | -0.0118 | -0.0269 | -0.000082 | +0.000139 | +0.00024 |
| 4090 Turbo × 10 | 20 | 15.660 | 15.268 | -2.50% | -0.0181 | -0.0276 | -0.0198 | -0.0096 | -0.000032 | +0.000090 | +0.00338 |

Each pair matches dataset, scene, profile, seed and physical GPU. The first table uses equal weights per run and the ratio of mean training times. Deltas are current minus previous. Higher PSNR and SSIM-Y are better. Lower LPIPS, depth MAE and time are better. Turbo × 10 includes the original six pairs and 14 more. The extra runs are excluded from the primary aggregate.

## Matched 4090 runs

The server used Linux, Python 3.11, PyTorch 2.7.0+cu128, CUDA Toolkit 12.8, GCC/G++ 12 and two 48 GB RTX 4090 cards. A fit occupied one card exclusively. The other could run an independent job. Training time is `training_sec` in `train.json`. Cumulative `save_s` ends after saving the checkpoint. Cumulative `layers_s` includes reference rendering and editable export. `process_s` is elapsed time for the training process. Independent verification, initial compilation, conversion and full evaluation are separate. The per-scene comparison tables show median times and mean image and depth metrics.

### Waymo 000 and 066

The baseline was public commit `bf695da` (v0.2.0). We used identical processed inputs, compatible pose annotations and a licensed body template. All five cameras covered 198 and 199 timestamps respectively, at 960 pixels wide throughout 41,400 updates. The primary comparison uses seeds 0, 1 and 2. Speed means `turbo960 --speed-priority`. The small first-round Turbo PSNR decrease prompted a further seven seeds, 3 through 9. Both results are retained.

| Scene | Profile | Pairs | Old s | New s | New through layers s | Old PSNR | New PSNR | Δ dynamic | Δ SSIM-Y | Δ LPIPS | Δ depth MAE m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | quality | 3 | 31.830 | 31.829 | 37.914 | 31.610 | 31.606 | +0.0278 | -0.00009 | +0.00011 | +0.0003 |
| 000 | turbo | 3 | 14.480 | 14.114 | 20.199 | 31.165 | 31.083 | -0.0979 | -0.00023 | +0.00084 | +0.0036 |
| 000 | speed | 3 | 12.279 | 12.018 | 17.701 | 30.688 | 30.707 | +0.1371 | +0.00004 | +0.00040 | -0.0002 |
| 066 | quality | 3 | 37.849 | 37.587 | 49.177 | 34.495 | 34.487 | +0.0266 | -0.00002 | +0.00005 | +0.0019 |
| 066 | turbo | 3 | 16.718 | 16.268 | 26.568 | 34.580 | 34.533 | +0.0140 | -0.00000 | +0.00003 | +0.0034 |
| 066 | speed | 3 | 14.460 | 14.033 | 23.848 | 34.073 | 34.116 | -0.0028 | +0.00016 | -0.00071 | +0.0023 |
| 000 | turbo × 10 | 10 | 14.520 | 14.179 | 20.197 | 31.124 | 31.098 | -0.0579 | -0.00007 | +0.00021 | +0.0015 |
| 066 | turbo × 10 | 10 | 16.807 | 16.369 | 27.925 | 34.621 | 34.611 | +0.0027 | +0.00000 | -0.00003 | +0.0052 |

For Turbo, both scenes had slightly lower mean PSNR and both had positive and negative changes across seeds. Below are paired full-image PSNR differences in dB. Positive means higher in the current version. The sample standard deviation describes the spread of the ten differences within each scene.

| Scene | Mean | Sample SD | Min | Max | Current higher |
| --- | ---: | ---: | ---: | ---: | ---: |
| 000 | -0.0258 | 0.0642 | -0.1189 | +0.0904 | 4/10 |
| 066 | -0.0104 | 0.1096 | -0.2063 | +0.1179 | 5/10 |

### All ten nuScenes mini scenes

The baseline is the pre-merge six-camera server development version. Public v0.2.0 supported five cameras. Both builds ran Quality with the original 649 half-width warmup steps included in the 41,400 updates. Seeds 0, 1 and 2 covered all 404 timestamps and 2,424 images per seed. The former server version lacked layer export. Compare its training loop time only.

| Scene | Profile | Pairs | Old s | New s | New through layers s | Old PSNR | New PSNR | Δ dynamic | Δ SSIM-Y | Δ LPIPS | Δ depth MAE m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scene-0061 | quality-warm | 3 | 47.122 | 45.236 | 50.345 | 31.791 | 31.775 | -0.0032 | +0.00001 | -0.00008 | -0.0007 |
| scene-0103 | quality-warm | 3 | 51.403 | 48.093 | 53.082 | 33.332 | 33.292 | -0.0228 | -0.00018 | +0.00035 | +0.0012 |
| scene-0553 | quality-warm | 3 | 24.962 | 24.320 | 28.249 | 37.799 | 37.756 | -0.0156 | -0.00003 | +0.00019 | -0.0005 |
| scene-0655 | quality-warm | 3 | 55.785 | 50.022 | 54.755 | 35.871 | 35.873 | -0.0115 | +0.00001 | -0.00015 | +0.0016 |
| scene-0757 | quality-warm | 3 | 39.229 | 38.133 | 42.327 | 34.326 | 34.289 | -0.0343 | -0.00010 | +0.00007 | -0.0001 |
| scene-0796 | quality-warm | 3 | 68.019 | 59.478 | 64.252 | 33.771 | 33.786 | +0.0581 | +0.00008 | -0.00030 | +0.0004 |
| scene-0916 | quality-warm | 3 | 45.393 | 43.681 | 49.120 | 30.177 | 30.194 | -0.0270 | +0.00001 | +0.00008 | -0.0002 |
| scene-1077 | quality-warm | 3 | 59.099 | 52.195 | 57.164 | 32.837 | 32.833 | -0.0356 | -0.00035 | +0.00090 | +0.0008 |
| scene-1094 | quality-warm | 3 | 52.839 | 49.085 | 54.253 | 29.135 | 29.135 | +0.0009 | -0.00039 | +0.00049 | +0.0005 |
| scene-1100 | quality-warm | 3 | 42.930 | 42.086 | 46.578 | 27.636 | 27.625 | +0.0069 | +0.00013 | -0.00015 | -0.0005 |

### nuScenes at 960 × 540 from the first update

The current-version runs below used seed 0 and 41,400 updates each. Q means `quality --full-resolution`. T means `turbo960`. Turbo uses smaller static and high-order appearance budgets. Quality retains considerably more detail in some scenes, especially 0796. For a detailed background use Quality when feasible.

| Scene | Frames | Tracks | Q s | Q PSNR | Q dynamic | Q depth m | T s | T PSNR | T dynamic | T depth m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scene-0061 | 39 | 80 | 45.821 | 31.543 | 33.926 | 0.423 | 11.642 | 29.334 | 32.309 | 1.032 |
| scene-0103 | 40 | 72 | 49.095 | 32.739 | 33.998 | 0.310 | 12.105 | 30.357 | 32.545 | 0.714 |
| scene-0553 | 41 | 25 | 26.054 | 37.502 | 29.405 | 0.107 | 14.110 | 37.915 | 32.716 | 0.156 |
| scene-0655 | 41 | 52 | 52.260 | 35.675 | 36.191 | 0.290 | 12.929 | 32.799 | 33.119 | 0.685 |
| scene-0757 | 41 | 19 | 39.525 | 33.908 | 31.361 | 0.235 | 11.447 | 32.415 | 31.515 | 0.642 |
| scene-0796 | 40 | 36 | 61.478 | 33.458 | 35.421 | 0.326 | 12.959 | 28.613 | 32.158 | 1.128 |
| scene-0916 | 41 | 86 | 45.351 | 29.729 | 34.353 | 0.713 | 12.043 | 27.603 | 33.668 | 1.539 |
| scene-1077 | 41 | 54 | 53.925 | 32.642 | 28.253 | 0.187 | 11.727 | 30.500 | 28.129 | 0.704 |
| scene-1094 | 40 | 80 | 50.719 | 28.841 | 28.572 | 0.541 | 11.482 | 27.622 | 29.613 | 1.307 |
| scene-1100 | 40 | 29 | 43.700 | 27.338 | 25.430 | 0.241 | 11.618 | 27.057 | 26.696 | 0.557 |

### Variation and lossless storage

Mean absolute differences below compare two fits from the same initialization. Older builds were repeated for 18 Waymo and ten nuScenes configurations (seed 0 on nuScenes). These describe measurement variation. No tolerance or correction based on those repeats has been applied.

| Dataset | Pairs | Old/old PSNR | Old/new PSNR | Old/old SSIM-Y | Old/new SSIM-Y | Old/old LPIPS | Old/new LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Waymo | 18 | 0.054367 | 0.043630 | 0.000139 | 0.000141 | 0.000373 | 0.000436 |
| nuScenes | 10 | 0.024186 | 0.036903 | 0.000195 | 0.000206 | 0.000575 | 0.000429 |

On the merged trainer, the RGB storage comparison alternated raw bytes and lossless packing for three seeds per scene. `--verify` checks every packed stack byte for byte. The first step matched on forward RGB, ordinal, transmittance bits, image and background gradients. See [000](benchmarks/v0.3.0/storage_000.csv) and [066](benchmarks/v0.3.0/storage_066.csv). Parallel accumulation order can affect the final fit.

| Scene | RGB | Train s | PSNR | Dynamic | SSIM-Y | LPIPS | Target MiB | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | raw | 14.204 | 31.138 | 32.066 | 0.91835 | 0.25137 | 1526.0 | 3912.6 |
| 000 | packed | 14.443 | 31.159 | 31.971 | 0.91845 | 0.25115 | 1019.3 | 3424.0 |
| 066 | raw | 16.354 | 34.567 | 28.083 | 0.97555 | 0.04948 | 1533.7 | 3619.8 |
| 066 | packed | 16.697 | 34.539 | 28.032 | 0.97532 | 0.04983 | 1035.6 | 3140.7 |



## Measurement details

- The 4090 CSV covers 173 production fits, 7,086,000 updates and 111,687 scored image pairs. Each model reloaded in a separate process at three timestamps per camera. The worst per-view mean absolute error was zero. All 143 models with export support reproduced every model tensor exactly when recomposed from layers. Failed legacy runs, diagnostic builds and repeat controls are separate.
- The scores use undistorted references on the original cameras and timestamps. Input fingerprints check alignment across versions. PSNR pools squared error over all selected RGB samples before taking the logarithm. Dynamic, static and human scores use the corresponding masks. Missing regions stay blank. SSIM-Y uses luminance and a valid 11 × 11 Gaussian window with σ=1.5. LPIPS uses AlexNet 0.1, averaged over individual views. No video encoding is involved.
- Geometry uses the nearest projected LiDAR point per pixel with time-aligned sensors. Waymo uses longitudinal ego coordinates between −2 and 80 m. nuScenes uses a horizontal radius below 80 m. Projected camera depth must lie between 0.2 and 80 m. An evaluation build omits the sky and affine correction and composites depth and coverage using the same geometry. Divide weighted depth by accumulated weight when the latter exceeds 0.05. The 1,835,684,426 target samples count repeated evaluations of the same inputs. `coverage` is the covered fraction. `depth_mae_m` and `depth_rmse_m` use covered points. `within_1m_of_all` divides by all targets. `training_depth_mae_m` summarizes training samples. The geometry check used an experimental build. The public render command reproduces image metrics.
- `options` includes `quality8 --full-resolution` and `fast960 --max-actor-scale 0.6`. `common` omits the body prior for device comparisons. `bugs`, `dense_turbo` and the mobile `dense` runs are described in [the contributor regression](contributor-overflow.md). `peak_allocated_mib` is the peak PyTorch allocation. Board samples include driver and desktop allocations.
- Editing tests exercised background and actor changes, visibility, keyframes, recomposition and motion export on 000, 066 and scene-0655. CLI checks exercised actor 52 on 066, road estimation and actor 11 on the sixth camera. Reloaded edited copies matched the preview pixel for pixel. These were headless backend tests. Desktop mouse interaction was not tested manually.

## Check the records and repeat a fit

`python tools/compare_v030.py` uses the standard library to validate combinations, update counts, reloads and score coverage, then recomputes the comparisons. `python tools/check_contributor.py` checks the separate diagnostics. Neither command needs a dataset or GPU.

For a real fit, see [deployment](deployment.md) and [preprocessing](preprocessing.md). Replace paths in these Bash examples and choose a separate directory per fit. Without a licensed template, omit `--smpl-model "$M"` and use Turbo for comparison with the `common` runs.

```bash
export CUDA_VISIBLE_DEVICES=0
W=/datasets/waymo_processed
N=/datasets/nuscenes_processed
B=outputs/bench
S=066
M=/models/SMPL_NEUTRAL.pkl
python -m instantdrive train --data "$W" --scene "$S" --seed 0 --decode fast --workers 32 \
  --profile quality --full-resolution --steps 41400 --smpl-model "$M" --layers --verify -o "$B/waymo"
python -m instantdrive verify "$B/waymo"
python -m instantdrive render "$B/waymo" --camera 0 1 2 3 4 --width 960 \
  --evaluate "$W" --detailed-metrics --no-video -o "$B/waymo/metrics"
python -m instantdrive train --data "$N" --scene scene-0655 --seed 0 --decode fast --workers 32 \
  --profile quality --steps 41400 --layers --verify -o "$B/mini"
python -m instantdrive verify "$B/mini"
python -m instantdrive render "$B/mini" --camera 0 1 2 3 4 5 --width 960 \
  --evaluate "$N" --detailed-metrics --no-video -o "$B/mini/metrics"
```

Change the seed, scene and profile as needed. For full-width six-camera Quality add `--full-resolution`. To compare Turbo storage pass `--rgb-storage raw` or `packed`. The mobile Waymo repeats used a separate `--input-cache`. See [the LPIPS tool](../tools/measure_lpips.py) for its evaluation dependencies. Keep licensed data and weights in the authorized environment. The repository includes aggregate measurements only.
