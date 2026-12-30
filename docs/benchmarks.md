# Reference measurements

These are individual runs on two prepared Waymo sequences. Scene IDs are local preprocessing indices. Reproducing the numbers requires the same frames, tracks, calibrations and masks. They are not performance guarantees.

## Linux server

Each scene used one NVIDIA GeForce RTX 4090. The server reported 49,140 MiB per board, driver 580.76.05, Ubuntu 20.04, GCC 12.5, Python 3.11.18, PyTorch 2.7.0+cu128, CUDA Toolkit 12.8.1, NumPy 1.26.4, SciPy 1.13.1 and OpenCV headless 4.11.0. The two jobs ran concurrently on different boards. The installed wheel was invoked outside the source directory. The extension was already built.

| Scene | Frames / views | Updates | CUDA training | Start to model | Final points | RGB PSNR | Dynamic PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 198 / 990 | 41,400 | 33.06 s | 41.45 s | 2,861,096 | 31.60 dB | 29.24 dB |
| 066 | 199 / 995 | 41,400 | 35.95 s | 48.27 s | 1,451,552 | 34.55 dB | 26.28 dB |

Both used `quality`, seed 0, five cameras and a 960-pixel training width. Scene 000 contained one retained moving vehicle. Scene 066 used 45 vehicles, 22 pedestrians and 3 cyclists. Six of these pedestrians used the optional user-supplied SMPL template and pose estimates, and the other 19 non-rigid actors used deformation fields. Fifteen candidate tracks without usable observations were reported separately. Each run committed the requested updates, covered all input views and recorded zero non-finite faults. All 15 test renders per model matched on reload. The exported MP4s decoded to 198 and 199 frames per camera respectively.

`train.json` also reported peak PyTorch reservations of 7,756 MiB for 000 and 6,372 MiB for 066. CUDA driver buffers are separate. The high-capacity server configuration is not an 8 GB preset.

## Windows laptop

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

## Measurement protocol

- `training_sec` measures the synchronized update loop including densification and finalization. `wall_sec` starts at the CLI entry point, before data and model imports, and stops after the checkpoint is written. It includes scene reading, calibration, projection, seeding, initialization, training and export. The prepared inputs may be in the OS file cache. Preprocessing raw Waymo records, first-time extension compilation, post-save comparisons, video encoding and metric evaluation are outside the reported reconstruction interval.
- Each model is loaded in a new process. `verify` compares absolute RGB differences to the training process at the first, middle and final timestamps across all cameras. The acceptance threshold for the worst mean absolute error per view is 0.0001 on RGB in [0,1].
- `render --evaluate` decodes original JPEGs, resizes with area filtering and undistorts at the rendered resolution. PSNR is computed from the total squared error divided by all RGB components, before conversion to video. Dynamic PSNR uses only the nonzero remapped dynamic masks. Empty regions return `null`. These are training-view reconstruction scores. They cannot establish shifted-view quality.
- `peak_allocated_bytes` and `peak_reserved_mib` are PyTorch statistics. `max_sampled_driver_buffers_mib` and `min_free_mib` sample additional device memory during training. Peaks can occur at different times. Do not treat the sum of separately measured peaks as an exact instantaneous total.
