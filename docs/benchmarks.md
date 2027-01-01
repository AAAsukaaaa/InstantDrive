# Reference measurements

> Historical measurements through v0.2.0. See the [v0.3.0 validation report](validation-v0.3.0.md) for the current protocol.

## 960 pixels from update 1 on an RTX 4090

See [the three-seed comparison](benchmark-4090.md) or [中文复测报告](benchmark-4090.zh-CN.md) for 24 matched-width fits and four supplementary warmup controls. The [28 individual records](benchmarks/rtx4090/runs.csv), [camera means](benchmarks/rtx4090/camera_means.csv) and [paired changes](benchmarks/rtx4090/paired_frames.csv) are available as CSV. To reproduce the main comparison without a GPU, run `python tools/compare_4090.py` from the repository root.

The historical runs below used two prepared Waymo sequences. Scene IDs are local preprocessing indices. Reproducing these numbers requires the same frames, tracks, calibrations and masks. Other environments and scenes may produce different results.

## Original Linux server reference (v0.1.0)

These historical runs at `9a69844` used the default 649-update half-resolution warmup. For a new run at 960 pixels from the first update, use `--profile quality --full-resolution`.

Each scene used one NVIDIA GeForce RTX 4090. The server reported 49,140 MiB per board, driver 580.76.05, Ubuntu 20.04, GCC 12.5, Python 3.11.18, PyTorch 2.7.0+cu128, CUDA Toolkit 12.8.1, NumPy 1.26.4, SciPy 1.13.1 and OpenCV headless 4.11.0. The two jobs ran concurrently on different boards. The installed wheel was invoked outside the source directory. The extension was already built.

| Scene | Frames / views | Updates | CUDA training | Start to model | Final points | RGB PSNR | Dynamic PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 198 / 990 | 41,400 | 33.06 s | 41.45 s | 2,861,096 | 31.60 dB | 29.24 dB |
| 066 | 199 / 995 | 41,400 | 35.95 s | 48.27 s | 1,451,552 | 34.55 dB | 26.28 dB |

Both used `quality`, seed 0, five cameras and a 960-pixel training width. Scene 000 contained one retained moving vehicle. Scene 066 used 45 vehicles, 22 pedestrians and 3 cyclists. Six of these pedestrians used the optional user-supplied SMPL template and pose estimates, and the other 19 non-rigid actors used deformation fields. Fifteen candidate tracks without usable observations were reported separately. Each run committed the requested updates, covered all input views and recorded zero non-finite faults. All 15 test renders per model matched on reload. The exported MP4s decoded to 198 and 199 frames per camera respectively.

`train.json` also reported peak PyTorch reservations of 7,756 MiB for 000 and 6,372 MiB for 066. CUDA driver buffers are separate. The high-capacity server configuration is not an 8 GB preset.

## Warm input cache on the RTX 4060 Laptop GPU

The following measurements use the editable `turbo960` implementation at `6262a4b`. All four runs started fresh optimizers with previously prepared, verified inputs. They used the complete five-camera grid at width 960 for all 41,400 updates. This machine did not use an SMPL template. These are single runs. Whole-board peaks include the desktop.

| Scene | Mode | Training s | Through model s | Through layers s | With reload s | Board peak MiB | PSNR dB | Static dB | Dynamic dB | Human dB | SSIM Y |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Standard | 52.96 | 58.97 | 59.44 | 60.46 | 6,699 | 31.11 | 31.11 | 32.11 | — | 0.91885 |
| 000 | Speed priority | 42.12 | 46.83 | 47.21 | 48.12 | 6,348 | 30.78 | 30.78 | 31.85 | — | 0.91166 |
| 066 | Standard | 50.51 | 55.84 | 56.86 | 57.41 | 6,010 | 34.74 | 35.53 | 28.23 | 26.36 | 0.97625 |
| 066 | Speed priority | 40.19 | 45.22 | 46.18 | 46.73 | 5,674 | 34.37 | 35.08 | 28.14 | 26.18 | 0.97264 |

These are cumulative times except for the training column. The Windows launcher preloaded the independent verifier, which could overlap layer export. First compilation, cache creation, rendering all training views, video encoding and per-frame PLY baking are separate costs. The background and instance budgets differ from the server `quality` profile. Compare across profiles only with that context. The detailed tables below retain earlier runs, including runs without an input cache.

## Earlier Windows laptop measurements

The Windows test was run natively on Windows 11 x64 with an RTX 4060 Laptop GPU (8,188 MiB reported by NVIDIA), a Core i7-12650H, 32 GB RAM, driver 621.47, MSVC 14.38, Python 3.11, PyTorch 2.7.0+cu128 and CUDA 12.8.1. A clean extension build took 70.49 s and is reused across runs. Training was run below normal CPU priority. The processor decoded eight input frames concurrently.

| Scene | Updates | CUDA training | Start to model | Board peak used | Minimum board free | RGB PSNR | Dynamic PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 16,000 | 16.52 s | 27.12 s | 5,297 MiB | 2,660 MiB | 29.56 dB | 27.91 dB |
| 066 | 16,000 | 22.53 s | 34.77 s | 4,829 MiB | 3,128 MiB | 33.05 dB | 24.53 dB |

The `auto` selector picked `laptop` with a 640-pixel training width. All 990 and 995 views were sampled. No body template was used. Scene 066 retained 45 vehicles and 25 deformable tracks, including all 22 retained pedestrians. Both models reloaded with zero error on 15 checks each. All five exported videos per scene decoded with the expected frame count.

The memory columns are sampled whole-board readings from `nvidia-smi` every 250 ms. They include a 1,465 MiB baseline from the desktop and other applications. GPU load reached 100% and temperature reached 66 °C and 71 °C respectively. The figures describe these runs and do not guarantee desktop responsiveness under other concurrent workloads. The two hardware tables also use different training resolutions and motion settings. Comparing their times as a hardware speed ratio would be misleading.

### Faster previews on the RTX 4060 Laptop GPU

For a short turnaround use `--profile laptop --steps 8000`. For the lowest peak memory use `--profile compact`. Both options still read the complete five-camera sequence. Here all four runs were evaluated on the same image grid as the 16,000-step laptop runs above, including the 480-pixel models. The three front cameras render at 640 × 427 and the side cameras at 640 × 295. Rounding uses the original JPEG aspect ratio once.

| Scene | Preset | Updates | CUDA training | Start to model | Board peak used | Minimum board free | RGB PSNR | Dynamic PSNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | laptop | 8,000 | 9.56 s | 19.17 s | 5,297 MiB | 2,660 MiB | 28.58 dB | 27.15 dB |
| 066 | laptop | 8,000 | 13.22 s | 24.53 s | 4,829 MiB | 3,128 MiB | 32.15 dB | 23.68 dB |
| 000 | compact | 10,000 | 5.72 s | 14.47 s | 3,433 MiB | 4,524 MiB | 27.39 dB | 26.59 dB |
| 066 | compact | 10,000 | 8.20 s | 18.52 s | 3,473 MiB | 4,484 MiB | 29.11 dB | 22.42 dB |

With 8,000 updates scene 066 took 10.24 s less and lost 0.90 dB of RGB PSNR. The compact model saved a further 6.01 s with a larger drop in fidelity. Keep the 16,000-update preset for the final pass when possible. All six laptop models passed the same 15-view reload check. Scores on the dynamic mask in 000 cover only 22,017 pixels across the entire sequence. Scene 066 has 11,130,013 dynamic pixels and is more useful for inspecting moving objects.

To repeat the comparison, change the scene ID or replace `--profile laptop --steps 8000` with `--profile compact`. Use a fresh directory for each run.

```sh
python -m instantdrive train --data /data/waymo_processed --scene 066 --profile laptop --steps 8000 --output outputs/quick_066 --verify
python -m instantdrive verify outputs/quick_066
python -m instantdrive render outputs/quick_066 --width 640 --camera 0 1 2 3 4 --evaluate /data/waymo_processed --no-video --output outputs/quick_066/views_640
```

### 960 pixels on the RTX 4060 Laptop GPU

Both 8 GB presets ran on the same laptop described above with 12 input workers, seed 0 and a fresh model for each run. Compiling the new extension from scratch took 70.50 s. All measurements below exclude compilation. The first timed fits used the original processed files with the optional input cache disabled. Files may have been in the operating system's cache. Desktop use at the start of these runs was 1,161 MiB.

| Scene | Preset | Views sampled | Updates | Training | Start to model | Board peak used | Minimum board free | Final points |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | `fast960` | 43,729 | 41,400 | 47.86 s | 57.82 s | 5,618 MiB | 2,339 MiB | 897,750 |
| 066 | `fast960` | 42,449 | 41,400 | 46.30 s | 57.62 s | 4,740 MiB | 3,217 MiB | 472,826 |
| 000 | `quality8` | 52,299 | 41,400 | 84.68 s | 94.97 s | 6,460 MiB | 1,497 MiB | 1,686,726 |
| 066 | `quality8` | 52,299 | 41,400 | 117.40 s | 129.34 s | 6,196 MiB | 1,761 MiB | 1,294,124 |

`fast960` trained at full width on every update. The camera schedule visited every input image at least 34 times on 000 and 33 times on 066. It reduced the number of updates using pairs of images, limited the static point budget and varied vehicle budgets with LiDAR coverage. Scene 000 used the `open` budget and 066 used `busy`. The server and `quality8` used a 649-update half-resolution warmup and 10,899 two-image updates. Model reload checks for all four laptop runs had zero maximum absolute error on the 15 reference renders.

Separate `fast960` repeats with `--input-cache` took 59.01 s and 58.97 s to create the input packs and finish fitting 000 and 066. Subsequent fits took 52.91 s and 51.60 s with the cache populated. The two packs occupied about 4.63 GiB combined. These measurements describe the two scenes and this laptop's power, thermal and desktop load conditions.

#### Scores at a common output width

Each model was rendered at 960 × 640 for cameras 0–2 and 960 × 443 for cameras 3–4. One set of calibrated targets and masks was used for each scene, including the original 640-pixel laptop checkpoint. The two server models reproduced their original RGB and dynamic PSNR scores to four decimal places on the same grid. SSIM-Y used a normalized grayscale image, an 11 × 11 Gaussian window with sigma 1.5 and a five-pixel crop on each edge.

| Scene | Training preset | RGB PSNR | Dynamic PSNR | Human mask PSNR | SSIM-Y |
| --- | --- | ---: | ---: | ---: | ---: |
| 000 | Server `quality` | 31.60 | 29.24 | — | 0.9340 |
| 000 | `fast960` | 30.53 | 28.71 | — | 0.9102 |
| 000 | `quality8` | 31.33 | 28.99 | — | 0.9269 |
| 000 | Earlier `laptop` | 29.10 | 26.79 | — | 0.8887 |
| 066 | Server `quality` | 34.55 | 26.28 | 23.40 | 0.9824 |
| 066 | `fast960` | 33.62 | 25.65 | 22.49 | 0.9758 |
| 066 | `quality8` | 34.36 | 26.21 | 22.94 | 0.9819 |
| 066 | Earlier `laptop` | 29.70 | 23.53 | 21.41 | 0.9406 |

PSNR values are in dB. All 990 and 995 images, respectively, were training views. Scene 000 has only 47,011 annotated dynamic pixels and no human mask pixels. Scene 066 has 24,345,739 dynamic pixels, with 1,130,031 human mask pixels. The server used a body prior for six people, while all 25 non-rigid tracks on the laptop used deformation fields. The scores measure these complete configurations, including their motion models and point limits.

### Editable 960-pixel scenes

These trials used one RTX 4060 Laptop GPU with 8 GB, an i7-12650H and Windows. The code and schedules are from commit `e73f497`. Each run started from untrained inputs, made 41,400 updates and processed the entire native camera grid from the first step. All runs included `--verify` and the layer export. Each input pixel was visited at least 32 times. The extension was already compiled. Original-view scoring and making videos take additional time.

The two settings are `--profile turbo960` (detail) and `--profile turbo960 --speed-priority` (speed). "Off" reads the prepared Waymo folders. "Hit" reuses decoded frames, initialization data and seed selection. The operating system can cache files for either run. All fitted parameters are new. Single runs vary with scheduling, the display workload and temperature.

| Scene | Mode | Cache | Training s | Model s | Layers s | With reload s | PyTorch reserved MiB | Board peak MiB | Minimum board free MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Detail | Off | 52.07 | 61.57 | 62.65 | 63.27 | 3,696 | 6,676 | 1,281 |
| 000 | Detail | Hit | 52.33 | 57.33 | 58.45 | 59.03 | 3,696 | 6,751 | 1,206 |
| 000 | Speed | Off | 42.21 | 50.69 | 51.58 | 52.17 | 3,486 | 6,327 | 1,630 |
| 000 | Speed | Hit | 42.34 | 47.09 | 48.11 | 48.71 | 3,458 | 6,300 | 1,657 |
| 066 | Detail | Off | 49.37 | 64.43 | 65.71 | 66.29 | 3,578 | 5,932 | 2,025 |
| 066 | Detail | Hit | 49.86 | 56.41 | 57.75 | 58.26 | 3,578 | 5,878 | 2,079 |
| 066 | Speed | Off | 40.00 | 52.78 | 53.91 | 54.42 | 3,518 | 5,755 | 2,202 |
| 066 | Speed | Hit | 40.59 | 46.18 | 48.24 | 48.88 | 3,518 | 5,761 | 2,196 |

Model and layers columns are elapsed times from the training CLI entry through writing the checkpoint and completing the self-contained layer directory respectively. “With reload” uses the desktop launcher's timer. Its verifier preloads CPU libraries and waits for the checkpoint and reference images to close before using CUDA. All eight runs matched the 15 reference images on reload. Board memory was sampled every 250 ms and includes the desktop.

| Scene | Mode | Cache | Static points | Actor points | RGB dB | Static dB | Dynamic dB | Human dB | SSIM-Y |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Detail | Off | 1,417,947 | 1,909 | 31.20 | 31.20 | 32.05 | — | 0.91929 |
| 000 | Detail | Hit | 1,417,588 | 1,909 | 31.17 | 31.17 | 32.14 | — | 0.91912 |
| 000 | Speed | Off | 1,138,450 | 1,909 | 30.70 | 30.70 | 31.86 | — | 0.91145 |
| 000 | Speed | Hit | 1,141,802 | 1,909 | 30.74 | 30.74 | 31.88 | — | 0.91175 |
| 066 | Detail | Off | 482,194 | 140,915 | 34.68 | 35.43 | 28.28 | 26.42 | 0.97600 |
| 066 | Detail | Hit | 491,023 | 140,915 | 34.65 | 35.40 | 28.30 | 26.37 | 0.97609 |
| 066 | Speed | Off | 324,936 | 140,915 | 34.22 | 34.92 | 28.08 | 26.29 | 0.97196 |
| 066 | Speed | Hit | 326,628 | 140,915 | 34.29 | 35.04 | 27.94 | 26.18 | 0.97207 |

The same evaluator re-rendered the saved server models at the same grid. Its RGB, static, dynamic and human scores were 31.60, 31.60, 29.24 and undefined on 000 and 34.55, 35.93, 26.28 and 23.40 dB on 066. SSIM-Y was 0.93400 and 0.98236. The 4090 used different model capacities, a 649-step reduced-resolution warm-up and more two-view updates. Six actors in 066 used the optional SMPL prior on the server. No such prior was used for these laptop fits.

- On 000, the dynamic mask contains only 47,011 pixels across 16 of the 990 views. There are no labeled human pixels. On 066, 24,345,739 dynamic and 1,130,031 human pixels were evaluated over 995 views. All results measure fitted cameras. Pixels behind occlusions or under a displaced camera have no reference in these scores.
- Use `render --camera 0 1 2 3 4 --width 960 --evaluate ROOT --detailed-metrics --no-video` with a checkpoint and a fresh output folder. Static PSNR excludes the remapped dynamic mask. Human PSNR uses the human mask when available. SSIM-Y averages all valid 11 × 11 luminance windows with Gaussian σ = 1.5, omitting five border pixels. The per-frame and pooled metrics agreed with an independent evaluation on both off-cache detail runs.
- `train.json` records decoded camera bytes, native-pixel coverage and completed update counts. The target images occupied 1,019.3 and 1,035.6 MiB on the GPU after reversible packing, verified byte for byte on all views. Color and motion parameters in the exported layers were retained. Reassembling all eight directories recovered all 20 model tensors exactly, including appearance and trajectory data. `dynamic.ply` is a preview of one frame. For editing, retain the [complete layer directory](editing.zh-CN.md).
- Editing and optional local road estimates are separate operations and are excluded from accuracy and timing measurements. The 066 model retained 70 tracks. Fifteen other tracks had insufficient evidence for initialization. One retained car had only three points, so even its largest measured channel change on removal across 20 views was just 3/255.

#### Repeat measurements with native layer output

Commit `c27d756` expands the 62 vertex attributes on the CPU in C++ when the training extension is loaded. The optimization schedule, camera grids and number of updates match the preceding table. The NumPy export works on a CPU without a CUDA build. All rows below are new runs on the same laptop. The fitted parameters differ between runs.

| Scene | Mode | Cache | Training s | Export only s | Through layers s | With reload s | Board peak MiB | Full dB | Static dB | Dynamic dB | Human dB | SSIM-Y |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | Detail | Off | 52.61 | 0.37 | 65.53 | 66.46 | 6,491 | 31.146 | 31.146 | 32.221 | — | 0.91921 |
| 000 | Detail | Hit | 52.93 | 0.47 | 59.90 | 61.00 | 6,491 | 31.207 | 31.207 | 32.047 | — | 0.91924 |
| 000 | Speed | Off | 43.06 | 0.29 | 56.12 | 57.17 | 6,191 | 30.698 | 30.698 | 31.908 | — | 0.91170 |
| 000 | Speed | Hit | 43.35 | 0.30 | 48.75 | 49.65 | 6,271 | 30.703 | 30.703 | 32.007 | — | 0.91164 |
| 066 | Detail | Off | 50.38 | 1.24 | 72.74 | 73.37 | 5,757 | 34.770 | 35.554 | 28.268 | 26.415 | 0.97635 |
| 066 | Detail | Hit | 51.34 | 1.30 | 59.33 | 59.99 | 5,749 | 34.760 | 35.530 | 28.312 | 26.383 | 0.97638 |
| 066 | Speed | Off | 40.73 | 1.18 | 62.02 | 62.64 | 5,541 | 34.344 | 35.064 | 28.100 | 26.158 | 0.97254 |
| 066 | Speed | Hit | 40.57 | 0.87 | 46.99 | 47.56 | 5,761 | 34.261 | 34.979 | 28.028 | 26.131 | 0.97198 |

The layer export column measures just the layer writer. The two cumulative columns start with CLI initialization. A cache hit reuses prepared inputs and seed data only. All eight runs completed 41,400 native-width updates and independent checks on 15 views. Across these eight runs the lowest observed board headroom was 1,466 MiB. In the uncached speed run on 066, input preparation took 14.08 s, compared with 7.30 s in the preceding experiment. These differences matter when budgeting the total time.

All eight exported folders reproduced the 20 saved tensors exactly when recomposed. On the earlier two detail checkpoints, comparing the new writer with the original writer gave identical bytes for 75 PLY files. Optional `export-motion` on scene 066 took 10.01 s for all 199 frames, compared with 25.95 s before caching local attributes. Both scenes yielded identical PLY bytes across all 397 frames. This optional export is outside the reconstruction timings. Undersampled objects and occluded roads require care when moving a foreground object.

## Measurement protocol

- `training_sec` measures the synchronized update loop including densification and finalization. `wall_sec` starts at the CLI entry point, before data and model imports, and stops after the checkpoint is written. It includes scene reading, calibration, projection, seeding, initialization, training and export. The prepared inputs may be in the OS file cache. Preprocessing raw Waymo records, first-time extension compilation, post-save comparisons, video encoding and metric evaluation are outside the reported reconstruction interval.
- Each model is loaded in a new process. `verify` compares absolute RGB differences to the training process at the first, middle and final timestamps across all cameras. The acceptance threshold for the worst mean absolute error per view is 0.0001 on RGB in [0,1].
- `render --evaluate` decodes original JPEGs, resizes with area filtering and undistorts at the rendered resolution. PSNR is computed from the total squared error divided by all RGB components, before conversion to video. Dynamic PSNR uses only the nonzero remapped dynamic masks. Empty regions return `null`. These are training-view reconstruction scores. They cannot establish shifted-view quality.
- `peak_allocated_bytes` and `peak_reserved_mib` are PyTorch statistics. `max_sampled_driver_buffers_mib` and `min_free_mib` sample additional device memory during training. Peaks can occur at different times. Do not treat the sum of separately measured peaks as an exact instantaneous total.
