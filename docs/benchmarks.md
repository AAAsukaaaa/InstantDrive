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

## Measurement protocol

- `training_sec` measures the synchronized update loop including densification and finalization. `wall_sec` starts at the CLI entry point, before data and model imports, and stops after the checkpoint is written. It includes scene reading, calibration, projection, seeding, initialization, training and export. The prepared inputs may be in the OS file cache. Preprocessing raw Waymo records, first-time extension compilation, post-save comparisons, video encoding and metric evaluation are outside the reported reconstruction interval.
- Each model is loaded in a new process. `verify` compares absolute RGB differences to the training process at the first, middle and final timestamps across all cameras. The acceptance threshold for the worst mean absolute error per view is 0.0001 on RGB in [0,1].
- `render --evaluate` decodes original JPEGs, resizes with area filtering and undistorts at the rendered resolution. PSNR is computed from the total squared error divided by all RGB components, before conversion to video. Dynamic PSNR uses only the nonzero remapped dynamic masks. Empty regions return `null`. These are training-view reconstruction scores. They cannot establish shifted-view quality.
- `peak_allocated_bytes` and `peak_reserved_mib` are PyTorch statistics. `max_sampled_driver_buffers_mib` and `min_free_mib` sample additional device memory during training. Peaks can occur at different times. Do not treat the sum of separately measured peaks as an exact instantaneous total.
