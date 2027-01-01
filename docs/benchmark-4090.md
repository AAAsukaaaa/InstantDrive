# Single-GPU RTX 4090 measurements on Waymo 000 and 066

> Historical measurements through v0.2.0. See the [v0.3.0 validation report](validation-v0.3.0.md) for the current protocol.

[Home](../README.md) · [Deployment](deployment.md) · [Scene editing](editing.md) · [28 runs](benchmarks/rtx4090/runs.csv) · [中文](benchmark-4090.zh-CN.md)

**960 pixels wide, 41,400 updates, all five cameras and every timestamp.** We retrained the legacy and current versions on the same card. Each configuration ran three times per scene for 24 primary fits. Four more fits checked the default warmup. The main control uses [v0.1.0 code](https://github.com/AAAsukaaaa/InstantDrive/commit/9a6984470c517861e347ff4f2b87787fe9d7fcd6) with its 649 half-resolution updates removed so every update runs at 960 pixels.

- **Choose Quality for background detail.** Global PSNR changed by −0.028 dB on 000 and +0.073 dB on 066. The SSIM-Y changes were below 0.0004 on both scenes. All six Quality commands, including layer export, exited within 49 seconds.
- **Try Turbo for fast iteration on moving actors.** On 066 it reduced training from 37.30 to 16.70 seconds. Dynamic and human PSNR rose about 1.86 and 2.63 dB, while static PSNR fell 0.36 dB. On 000 the global score fell about 0.47 dB.
- **Use Speed for the quickest preview.** It trained in 12.26 and 14.39 seconds and cost about 0.90 and 0.55 dB in global PSNR on 000 and 066. Inspect the road and distant detail before choosing it.

## Time to fit and save a scene

| Scene | Mode | Train s | Range s | Time Δ | To model s | With layers s | Process s | Peak GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Legacy full | 34.05 | 33.95–34.52 | — | 42.19 | — | 42.84 | 9.63 |
| 000 | Quality | 31.86 | 31.32–31.98 | -6.4% | 37.34 | 38.20 | 38.75 | 8.36 |
| 000 | Turbo | 14.43 | 14.34–14.55 | -57.6% | 19.66 | 20.21 | 20.74 | 5.25 |
| 000 | Speed | 12.26 | 12.10–12.30 | -64.0% | 17.45 | 17.93 | 18.51 | 4.85 |
| 066 | Legacy full | 37.30 | 37.08–37.83 | — | 49.15 | — | 49.92 | 7.06 |
| 066 | Quality | 37.72 | 37.39–37.72 | +1.1% | 46.86 | 47.64 | 48.29 | 5.86 |
| 066 | Turbo | 16.70 | 16.64–16.82 | -55.2% | 26.00 | 26.88 | 27.42 | 4.40 |
| 066 | Speed | 14.39 | 14.39–14.49 | -61.4% | 23.82 | 24.63 | 25.18 | 4.21 |

Times are medians over three seeds. The range gives the minimum and maximum training times. Time to model, time with layers and process time are cumulative. The legacy version has no editable layer export. Sampled board memory includes the monitor.

With matched budgets, training time fell 6.4% on 000 and rose 1.1% on 066. The ranges on 066 overlap. These three seeds give no evidence of a consistent training speedup for the busier scene at the same budget. Time through the saved checkpoint fell 11.5% and 4.7%, respectively. Median times including editable layers were 38.20 and 47.64 seconds for Quality. Timing the entire Quality command from interpreter launch until exit gave **38.75 s and 48.29 s**.

Turbo uses `--profile turbo960`. Speed adds `--speed-priority`. Relative to the full-width legacy control, Turbo reduced median training time by 57.6% and 55.2%. Speed reduced it by 64.0% and 61.4%. Both presets change the sampling schedule and Gaussian budgets while retaining all five cameras, timestamps, actors, steps and target widths. These measurements capture the full preset changes and cannot isolate the effect of any one CUDA kernel.

## Image quality

| Scene | Mode | RGB dB ↑ | Static dB ↑ | Dynamic dB ↑ | Human dB ↑ | SSIM-Y ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Legacy full | 31.612 | 31.612 | 29.157 | — | 0.93433 | 0.19925 |
| 000 | Quality | 31.584 | 31.584 | 29.016 | — | 0.93432 | 0.19914 |
| 000 | Turbo | 31.137 | 31.137 | 32.063 | — | 0.91835 | 0.25149 |
| 000 | Speed | 30.713 | 30.713 | 31.870 | — | 0.91102 | 0.27107 |
| 066 | Legacy full | 34.406 | 35.747 | 26.220 | 23.479 | 0.98187 | 0.03542 |
| 066 | Quality | 34.479 | 35.851 | 26.221 | 23.488 | 0.98225 | 0.03498 |
| 066 | Turbo | 34.602 | 35.390 | 28.083 | 26.106 | 0.97540 | 0.04989 |
| 066 | Speed | 33.854 | 34.576 | 27.612 | 25.994 | 0.97062 | 0.05858 |

Each score averages the three full-sequence scores. Higher PSNR and SSIM-Y are better. Lower LPIPS is better. Static, dynamic and human columns use **masks on the composite render**. Measuring the completeness of an isolated layer requires separate inspection.

- On 000 just 16 of 990 images have any dynamic pixels, all in the front camera at frames 182–197. The region covers 47,011 pixels or 0.0088% of the sequence. There are no human pixels. Track 54 is valid from frame 166, before the first nonempty motion mask. Static pixels dominate the global score.
- On 066 the masks include dynamic pixels in 976 of 995 images and human pixels in 473, covering 4.54% and 0.21% of all pixels respectively. Across all three seeds Turbo gained between 1.74 and 1.94 dB on dynamic regions and between 2.55 and 2.71 dB on human regions. Global PSNR increased 0.196 dB while SSIM-Y fell 0.00647. Pixel errors and local structure rank the fits differently.
- Lower LPIPS is better. On 000 and 066 respectively, changes from legacy were -0.00011 and -0.00043 for Quality, +0.05224 and +0.01447 for Turbo, and +0.07182 and +0.02317 for Speed. Turbo improved dynamic PSNR while increasing the full-image perceptual distance.

### Differences from the full-width control

The differences below use new minus legacy before display rounding. A negative LPIPS change indicates an improvement.

| Scene | Mode | RGB ΔdB | Static ΔdB | Dynamic ΔdB | Human ΔdB | SSIM-Y Δ | LPIPS Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Quality | -0.028 | -0.028 | -0.140 | — | -0.00000 | -0.00011 |
| 000 | Turbo | -0.474 | -0.475 | +2.906 | — | -0.01598 | +0.05224 |
| 000 | Speed | -0.899 | -0.899 | +2.713 | — | -0.02331 | +0.07182 |
| 066 | Quality | +0.073 | +0.104 | +0.001 | +0.009 | +0.00037 | -0.00043 |
| 066 | Turbo | +0.196 | -0.357 | +1.864 | +2.627 | -0.00647 | +0.01447 |
| 066 | Speed | -0.551 | -1.172 | +1.392 | +2.515 | -0.01125 | +0.02317 |

### The five cameras on 066

Turbo improved dynamic PSNR in every camera. Its full-image PSNR changed by about +0.84 dB in front and +0.61 dB in front left, but fell about 0.77 dB in front right. The pooled score hides the differences across views. Values other than LPIPS are in dB. Each Δ compares with the legacy score for that camera.

| Camera | Legacy RGB | Quality RGB Δ | Turbo RGB Δ | Turbo static Δ | Turbo dynamic Δ | Turbo LPIPS Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 Front | 33.180 | +0.019 | +0.835 | +0.187 | +3.603 | +0.00816 |
| C1 Front left | 33.597 | +0.008 | +0.612 | -0.012 | +2.136 | +0.01614 |
| C2 Front right | 35.570 | +0.112 | -0.773 | -1.274 | +2.392 | +0.00926 |
| C3 Left | 35.605 | -0.009 | -0.185 | -0.445 | +0.225 | +0.03351 |
| C4 Right | 35.320 | +0.357 | -0.191 | -0.662 | +0.806 | +0.00529 |

See [camera means](benchmarks/rtx4090/camera_means.csv) and [paired frame distributions](benchmarks/rtx4090/paired_frames.csv) for both scenes.

### Local check on a traffic light

After viewing seed 0 we selected a 15 × 15 patch centered on (913, 113) in the front camera of 066 at frame 144, using zero-based coordinates at 960 × 640. A separate RTX 4060 Laptop GPU loaded the three server-trained Speed checkpoints. The values below are mean RGB triplets from the unencoded 8-bit images rounded to integers.

| Camera reference | Speed seed 0 | Speed seed 1 | Speed seed 2 |
| --- | --- | --- | --- |
| 244, 24, 12 | 114, 10, 113 | 212, 13, 13 | 212, 10, 12 |

The lamp appeared purple in seed 0 and red in the other two runs. Independently recomputed PSNR for the frame matched the server records to five decimal places in all three cases. An aggregate score can miss localized color failures. This post hoc sample cannot estimate the frequency of light-color errors.

### Distribution of paired image changes

We compare RGB PSNR for the same scene, seed, camera and timestamp. P10 and P90 are the tenth and ninetieth percentiles of the per-image differences. Each pair carries equal weight here. Whole-scene PSNR pools squared errors across pixels. Adjacent frames are correlated.

| Scene | Mode | Pairs | P10 | Median | P90 | Improved | Lost > 1 dB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Quality | 2,970 | -0.205 | -0.006 | +0.192 | 48.3% | 0.7% |
| 000 | Turbo | 2,970 | -1.432 | -0.572 | +0.226 | 16.6% | 23.6% |
| 000 | Speed | 2,970 | -1.968 | -0.985 | -0.133 | 7.2% | 49.3% |
| 066 | Quality | 2,985 | -0.123 | +0.012 | +0.242 | 55.6% | 0.2% |
| 066 | Turbo | 2,985 | -0.643 | +0.461 | +1.458 | 71.5% | 6.4% |
| 066 | Speed | 2,985 | -2.118 | -0.200 | +0.958 | 41.0% | 27.1% |

## Work per fit and editable outputs

| Scene | Mode | View samples | Actor points | All points | Input | Setup | Save | Layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Legacy full | 52,299 | 1,909 | 2,916,912 | 3.59 | 3.51 | 0.59 | — |
| 000 | Quality | 52,299 | 1,909 | 2,914,818 | 2.64 | 2.25 | 0.60 | 0.75 |
| 000 | Turbo | 44,379 | 1,909 | 1,425,463 | 2.71 | 2.24 | 0.31 | 0.37 |
| 000 | Speed | 43,689 | 1,909 | 1,147,832 | 2.69 | 2.30 | 0.26 | 0.32 |
| 066 | Legacy full | 52,299 | 295,322 | 1,514,520 | 6.47 | 5.11 | 0.36 | — |
| 066 | Quality | 52,299 | 295,322 | 1,537,473 | 6.07 | 2.73 | 0.36 | 0.66 |
| 066 | Turbo | 43,809 | 173,615 | 641,734 | 6.09 | 2.52 | 0.63 | 0.71 |
| 066 | Speed | 42,449 | 173,615 | 484,572 | 6.15 | 2.60 | 0.58 | 0.67 |

An update may use one or two views. View samples include repeated visits. Counts refer to Gaussians in the final model, including rigid, deformable and human nodes under actor points. Times are separate stage medians in seconds and can sum to a slightly different value from the median cumulative time. The last column isolates layer export. Saving reference images and temporary directory cleanup contribute to the cumulative time.

Each new fit exported the static scene, local actor Gaussians and motion data. All 20 sets recomposed into exactly matching model tensors. On Quality seed 0 we hid vehicle 54 in 000 and added lane offset and yaw keyframes to vehicle 52 in 066. Reloads of the saved copies reproduced the preview images pixel for pixel at the test frames. These actor edits left the static layer unchanged. Previously occluded surfaces can retain traces of a vehicle. The [editing guide](editing.md) demonstrates a separate local road estimate. Edited scenes were excluded from quality scoring.

## Supplementary controls with default warmup

Both the original release and default Quality start with 649 half-resolution updates. These seed-0 runs help interpret historical commands. They are excluded from the primary comparisons.

| Scene | Mode | Train s | To model s | With layers s | RGB dB | Dynamic dB | SSIM-Y | LPIPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Legacy default | 33.16 | 41.57 | — | 31.585 | 29.301 | 0.93390 | 0.20156 |
| 000 | Quality warmup | 30.93 | 36.45 | 37.31 | 31.611 | 29.119 | 0.93399 | 0.20134 |
| 066 | Legacy default | 36.04 | 46.52 | — | 34.537 | 26.268 | 0.98229 | 0.03529 |
| 066 | Quality warmup | 36.31 | 47.80 | 48.52 | 34.526 | 26.276 | 0.98239 | 0.03518 |

## Test conditions

- All 28 fits ran sequentially on one NVIDIA GeForce RTX 4090. The server reported **49,140 MiB** per board and a 450 W power limit. Board memory was sampled about once per second and includes about 395 MiB for the monitoring process. A short peak could fall between samples.
- The training environment used Python 3.11, PyTorch 2.7.0+cu128, CUDA Toolkit 12.8.1, driver 580.76.05, GCC 12.5, NumPy 1.26.4 and OpenCV 4.11.0. We prebuilt both extensions. Each fresh training process used `--workers 32 --decode fast --verify` with the application input and seed caches disabled. Operating system file caches were left in place. Other jobs could use the second GPU and shared host resources.
- Sequence 000 contains 198 timestamps, 990 views and one tracked vehicle. Sequence 066 contains 199 timestamps, 995 views and 70 tracks (45 vehicles, 22 pedestrians and three cyclists). It uses 45 rigid nodes, 19 deformable nodes and six SMPL nodes. Every run used the same processed inputs and body prior. Cameras 0–2 have 960 × 640 images and cameras 3–4 have 960 × 443 images.
- We rotated the scene and mode order across seeds 0, 1 and 2. Each run executed 41,400 verified optimizer updates. `iterations=41401` in `settings.json` is an exclusive upper bound. The main experiment used full width from the first update. All five cameras and all timestamps were sampled. At each matched seed Quality drew the same number of views from each camera and the same number of dynamic views as the full-width legacy control.
- The control used [9a69844](https://github.com/AAAsukaaaa/InstantDrive/commit/9a6984470c517861e347ff4f2b87787fe9d7fcd6) with a [two-line schedule patch](benchmarks/rtx4090/full-960.patch). The new trainer and the common evaluation renderer used [751ecb9](https://github.com/AAAsukaaaa/InstantDrive/commit/751ecb93a0e94e90e04bc42b9c89dff54d5a4ed3). All 63 shared optimizer settings matched between Quality and the full-width control.
- We report the median time for each scene, with relative changes computed as `100 × (new median / legacy median − 1)`. Training spans the CUDA-synchronized optimization loop. Time to model spans CLI entry through `model.pt` save. Time with layers also includes saving 15 reference views, cleaning temporary inputs and exporting the complete editable scene. Process time spans external Python launch through exit. The legacy command also writes the 15 reference views and has no layer export. These intervals overlap. First compilation, independent reload, evaluation and encoding are timed separately.
- Independent reloads covered the first, middle and last timestamps of each model on all five cameras, 420 renders in total. The maximum per-view RGB mean absolute error was 0. We recomposed all 20 new layer sets and checked every model tensor for identical values and dtypes.

## Metrics

We evaluated all 27,790 images from the 28 runs at their original training poses. Targets were area-resized and undistorted. Scores use floating-point renders before 8-bit conversion or encoding. Each run yields one score per metric, averaged equally across the three seeds for that scene.

- Global PSNR uses `−10 log10(MSE)` after pooling RGB squared errors and component counts over all images. The dynamic region uses nonzero pixels in `fine_dynamic_masks/all`, with the complement used for the static region. Human pixels come from `fine_dynamic_masks/human` and are reported separately. A dash indicates an empty region.
- SSIM-Y uses a grayscale image, an 11 × 11 Gaussian window with σ = 1.5 and the count of valid windows as weights. LPIPS uses AlexNet v0.1 and gives each image equal weight. The input is floating-point RGB in [0,1], with `normalize=True` and TF32 off for the perceptual network. Per-frame PSNR computed during this pass agreed with the main pass within 0.000005 dB.
- The two sequences measure reconstruction at **training views**. Repeated runs capture some variability on these sequences. No lateral-view ground truth was available, so novel-view quality remains unmeasured.

## Reproduce the runs

Follow the [deployment guide](deployment.md) for the compiler, environment and first build. Provide the same processed sequences, masks, human poses and licensed SMPL template. The IDs `000` and `066` refer to local preprocessing indices. Verify the actual inputs before comparing results. Run the following Bash snippets from a full clone. Set the absolute paths for your machine and use fresh output directories outside the dataset.

```bash
ROOT="$(pwd)"
DATA=/data/waymo/processed_5view/training
BODY=/models/SMPL_NEUTRAL.pkl
OUT="$ROOT/outputs/rtx4090-960"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH PYTHONSAFEPATH
python -m instantdrive build
```

### Prepare both legacy controls

Create a worktree for the original defaults and a separate one for the strict full-width control. The patch removes the two values after `--res_downscales` and `--res_downscale_until_iter`. Keeping those flags overrides both lists with empty lists.

```bash
OLD="$ROOT/../id-legacy-960"
STOCK="$ROOT/../id-legacy-default"
git worktree add --detach "$OLD" 9a69844
git worktree add --detach "$STOCK" 9a69844
git -C "$OLD" apply --check "$ROOT/docs/benchmarks/rtx4090/full-960.patch"
git -C "$OLD" apply "$ROOT/docs/benchmarks/rtx4090/full-960.patch"
(cd "$OLD" && python -m instantdrive build)
(cd "$STOCK" && python -m instantdrive build)
```

### Train and score

The example below runs a single seed for 000. Each fit writes to its own directory. In the full experiment all training and independent reload checks finished before scoring began.

```bash
fit() (
  set -e
  scene="$1"
  seed="$2"
  name="$3"
  run="$OUT/seed$seed/$name/$scene"
  case "$name" in
    before)  cd "$OLD" || exit 1; set -- --profile quality ;;
    stock)   cd "$STOCK" || exit 1; set -- --profile quality ;;
    compat)  cd "$ROOT" || exit 1; set -- --profile quality --layers ;;
    quality) cd "$ROOT" || exit 1; set -- --profile quality --full-resolution --layers ;;
    turbo)   cd "$ROOT" || exit 1; set -- --profile turbo960 --full-resolution --layers ;;
    speed)   cd "$ROOT" || exit 1; set -- --profile turbo960 --full-resolution --speed-priority --layers ;;
    *) exit 2 ;;
  esac
  python -m instantdrive train --data "$DATA" --scene "$scene" "$@" --steps 41400 --workers 32 --decode fast --seed "$seed" --smpl-model "$BODY" --verify -o "$run" || exit 1
  cd "$ROOT" || exit 1
  python -m instantdrive verify "$run"
)

score() (
  set -e
  cd "$ROOT" || exit 1
  run="$OUT/seed$2/$3/$1"
  python -m instantdrive render "$run" --width 960 --camera 0 1 2 3 4 --evaluate "$DATA" --detailed-metrics --no-video -o "$run/metrics"
)

for mode in before quality turbo speed; do fit 000 0 "$mode" || exit 1; done
for mode in before quality turbo speed; do score 000 0 "$mode" || exit 1; done
```

For the complete run, replace the two example loops with these loops or use a fresh `OUT`. The [run order](benchmarks/rtx4090/order.csv) uses LF line endings and the columns index, scene, seed and mode.

```bash
tail -n +2 docs/benchmarks/rtx4090/order.csv | while IFS=, read -r i scene seed mode; do fit "$scene" "$seed" "$mode" || exit 1; done
tail -n +2 docs/benchmarks/rtx4090/order.csv | while IFS=, read -r i scene seed mode; do score "$scene" "$seed" "$mode" || exit 1; done
```

### Optional perceptual score

The [LPIPS tool](../tools/measure_lpips.py) renders the five cameras directly from `model.pt`, compares each PSNR against `frame_metrics.csv` and stops on a discrepancy over 0.001 dB. It passes unencoded RGB batches to a separate Python process. Training runs independently of LPIPS.

The evaluation process used `lpips==0.1.4`, PyTorch `2.0.0+cu117` and torchvision `0.15.0+cu117`. Install `lpips==0.1.4` in a separate environment with compatible PyTorch and torchvision versions. Place a trusted `alexnet-owt-7be5be79.pth` in that environment's `torch.hub.get_dir()/checkpoints`. The worker checks the hash prefix and disables automatic downloads. The main environment renders on CUDA even if the LPIPS worker uses `--device cpu`.

```bash
LPIPS_PYTHON=/path/to/evaluation/bin/python
"$LPIPS_PYTHON" -c 'import torch, torchvision, lpips; print(torch.hub.get_dir())'
run="$OUT/seed0/quality/000"
python tools/measure_lpips.py "$run" --data "$DATA" --reference "$run/metrics/frame_metrics.csv" --lpips-python "$LPIPS_PYTHON" -o "$run/perceptual"
```

See `perceptual/lpips.json` and `perceptual/lpips.csv`. Keep data, calibration, model weights, licensed priors and visual examples inside the authorized environment.

### Summarize

The [comparison script](../tools/compare_4090.py) uses the Python standard library. The first command selects the full-resolution trials from the 28 published rows. The second reads your training, reload and render reports using the directory structure above. A single seed on 000 is enough for a quick comparison. Each included mode needs the same seeds as its control. The script checks the schedule, scene, update count, view coverage and reload. Missing LPIPS and empty human regions produce blank fields.

```bash
python tools/compare_4090.py
python tools/compare_4090.py --root "$OUT"
```

The output is CSV with median times, mean quality scores and `training_time_change_pct` relative to the full-width control. A negative value indicates less training time. Summarizing saved reports works on a machine without a GPU.

### Use the resulting scenes

The new `model.pt` is directly renderable. `layers/static.ply` is the static Gaussian layer. `layers/actors/` contains local Gaussians, motion and optional deformation data for each track. `layers/dynamic.ply` is a single world-space snapshot. Copy the entire `layers/` directory for editing or regenerate it with `export-layers` from a trusted checkpoint. See [scene editing](editing.md) for hiding, moving, keyframing and saving a separate scene.
