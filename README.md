# InstantDrive v0.4.0

[简体中文](README.zh-CN.md) · [Install v0.4.0](#install) · [Deployment](docs/deployment.md) · [Scene editing](docs/editing.md) · [Preprocessing](docs/preprocessing.md) · [Motion models](docs/smpl-residual.md) · [v0.3.0 measurements](docs/validation-v0.3.0.md) · [CUDA fix](docs/contributor-overflow.md) · [Earlier results](docs/benchmarks.md) · [Architecture](docs/architecture.md)

InstantDrive turns a five-camera Waymo or six-camera nuScenes sequence, LiDAR returns and tracks into an editable 3D Gaussian scene. One CUDA training loop fits the street, moving vehicles, pedestrians, cyclists, sky, cameras and color corrections. A saved scene renders without the dataset. The repository includes the C++ and CUDA code adapted from [InstantGS](https://github.com/jonggul2/InstantGS) and [DriveStudio](https://github.com/ziyc/drivestudio).

**New in v0.4.0**  You can reserve frames before conversion, estimate pedestrian poses with CUDA HMR2 and learn local motion after skinning. nuScenes pushables can be edited independently. [Adaptive smoothing, joint weighting and annotated cart constraints](docs/smpl-residual.md) are experimental and opt-in. Standard fits keep the previous motion model and require no pose weights or manual labels.

**Compatibility** Dense pixels can cross the former candidate limit of 131,071 without aborting training. Five-camera checkpoints remain compatible. Turbo keeps lossless RGB packing on 8 GB GPUs. Projects pinned to v0.1.0 can use the [standalone patch](docs/contributor-overflow.md#patch-for-v010-forks).

**Choose a starting point**

| Goal | Training arguments | Output |
| --- | --- | --- |
| Maximum background capacity on a server | `--profile quality --full-resolution --layers` | 960 px wide, 41,400 updates, editable layers |
| Lower latency or 8 GB GPU | `--profile turbo960 --layers` | Same width and updates, scene-dependent budgets |
| Shortest preset at this resolution | `--profile turbo960 --speed-priority --layers` | Smaller static budget and less frequent high-order color updates |
| Edit a saved checkpoint | `export-layers RUN --frame 144 -o NEW_DIR` | A portable layer folder, no retraining |

The 960 presets keep the sensor aspect ratios. In our five-camera sequences the three front cameras render at 960 × 640 and both side cameras at 960 × 443. The original `quality` schedule starts with 649 lower-resolution updates. Use `--full-resolution` for the target width on every update. Both `turbo960` variants already do this. `auto` may choose a narrower profile.

## Measured on v0.3.0

Each cell shows **training seconds / training-view PSNR in dB**. Every Waymo fit used a single GPU, every camera, 960-pixel targets from the first update and exactly 41,400 updates. The 48 GB RTX 4090 runs include eligible SMPL priors. Each server entry reports median time and mean PSNR over three seeds.

| Waymo | 4090 Quality | 4090 Turbo | 4090 Speed |
| --- | ---: | ---: | ---: |
| 000 | 31.83 s / 31.61 | 14.11 s / 31.08 | 12.02 s / 30.71 |
| 066 | 37.59 s / 34.49 | 16.27 s / 34.53 | 14.03 s / 34.12 |

The 8 GB RTX 4060 Laptop rows are single runs with prepared input cache hits and no SMPL. The last two columns include startup, training and saving the model and reference views. They measure time through layer export and through independent reload respectively.

| Waymo | 4060 Turbo | 4060 Speed | Turbo through layers | Turbo through verification |
| --- | ---: | ---: | ---: | ---: |
| 000 | 50.25 s / 31.12 | 40.72 s / 30.72 | 54.97 s | 55.68 s |
| 066 | 47.75 s / 34.71 | 39.01 s / 34.34 | 53.65 s | 54.14 s |

We ran 37 full-width, 41,400-step fits on the 4060 Laptop with cold, warm or disabled input caches. Within one minute, 37 finished training, 24 finished layer export and 21 finished independent verification. Peak sampled board use reached 6,449 MiB including the desktop. Turbo averaged 37.86 s / 30.42 dB on nuScenes mini.

The 10 nuScenes mini scenes ran at 960 × 540 for all 41,400 updates on the 4090. Full-width Quality averaged 46.79 s / 32.34 dB and Turbo averaged 12.21 s / 30.42 dB. The longest Quality fit, `scene-0796`, took 61.48 seconds. Timing depends on scene density, GPU and profile.

Training time excludes first compilation, raw-data conversion, saving, verification and video export. Training-view metrics do not measure quality under camera shifts. See [matched measurements](docs/validation-v0.3.0.md) and [the dense-scene CUDA fix](docs/contributor-overflow.md). Run `python tools/compare_v030.py` to check and summarize the released CSVs.

## Install

[**Download the v0.4.0 wheel**](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/instantdrive-0.4.0-py3-none-any.whl) · [SHA256SUMS](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/SHA256SUMS) · [Release notes](https://github.com/AAAsukaaaa/InstantDrive/releases/tag/v0.4.0)

The same wheel works on Windows x64 and Linux x86-64. It includes the C++ and CUDA sources. You compile the extension locally in step 3. No Git checkout is required for the wheel.

### 1. Set up Python and CUDA

Use Python 3.11, a compatible NVIDIA driver, CUDA Toolkit 12.8 with `nvcc` and a GPU with compute capability 8.0 or newer. On Linux we tested GCC/G++ 12. On Windows install the “Desktop development with C++” workload in Visual Studio 2022 Build Tools, including MSVC v143 and the Windows SDK. See the [deployment guide](docs/deployment.md) for toolchain setup.

For a fresh install, run `python -m venv .venv` outside any InstantDrive checkout. Activate it with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. To upgrade a v0.3.0 wheel, activate its existing environment instead.

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

### 2. Choose one installation method

**Direct download (recommended).** pip downloads the official wheel and verifies its SHA-256 checksum.

```sh
python -m pip install --upgrade "https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/instantdrive-0.4.0-py3-none-any.whl#sha256=a1f5c7b81a2a0c956be06b6f1b6ca2967915abb799b72c647204f84933dfeff5"
```

**Local wheel.** Download [instantdrive-0.4.0-py3-none-any.whl](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/instantdrive-0.4.0-py3-none-any.whl) and [SHA256SUMS](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/SHA256SUMS) into the same folder. In that folder, run `sha256sum -c SHA256SUMS` on Linux. In PowerShell, compare the hash from `Get-FileHash -Algorithm SHA256 .\instantdrive-0.4.0-py3-none-any.whl` with the first field in `SHA256SUMS`. Install only if the checksum matches.

```sh
python -m pip install --upgrade ./instantdrive-0.4.0-py3-none-any.whl
```

**Editable source.** Choose this option for development, tests and the scripts under `tools/`. The `git switch` line pins the source to v0.4.0. Skip that line to develop on `main`.

```sh
git clone https://github.com/AAAsukaaaa/InstantDrive.git
cd InstantDrive
git switch --detach v0.4.0
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
```

### 3. Build and verify

Run these commands after installing or upgrading. For a wheel installation, stay outside the source checkout so Python imports the installed package.

```sh
python -m pip check
python -m instantdrive build
python -c "import instantdrive as m; print(m.__version__, m.__file__)"
```

For v0.4.0, the last command should print `0.4.0` and the expected package path. To precompile for an RTX 4060 or 4090 without a visible GPU, use `python -m instantdrive build --arch 8.9` in place of the build command above.

- Only [raw Waymo TFRecord conversion](docs/preprocessing.md) needs `python -m pip install "protobuf>=4.25,<7" "google-crc32c>=1.5,<2"`.
- From a source checkout, run `python -m unittest discover -s tests -v`. Set `INSTANTDRIVE_TEST_CUDA=1` to include the five- and six-camera CUDA tests.

## Reconstruct and verify

For raw Waymo or nuScenes, see [optional CUDA body pose estimation](docs/preprocessing.md#pedestrian-poses).
Use `preprocess --hmr2 PATH` to generate poses, then `train --smpl-model PATH` to fit articulated pedestrians.
Add `--smpl-residual-knots 32` to training to learn bounded per-vertex displacements after skinning.
For nuScenes, `preprocess nuscenes --include-pushables` keeps annotated pushable objects as separate tracks.
Both features are opt-in. See the [Chinese guide](docs/smpl-residual.zh-CN.md).
Both flags are optional. Supply the two different licensed assets locally.

Replace the root with your [processed dataset](#processed-waymo-data). Use a fresh output folder for each run. These Bash commands select one GPU.

```bash
export CUDA_VISIBLE_DEVICES=0
DATA=/datasets/waymo_processed
RUN=outputs/066-quality
python -m instantdrive train --data "$DATA" --scene 066 --profile quality --full-resolution --steps 41400 --layers --verify -o "$RUN"
python -m instantdrive verify "$RUN"
python -m instantdrive render "$RUN" --camera 0 1 2 3 4 --width 960 --evaluate "$DATA" --detailed-metrics --no-video -o "$RUN/metrics"
```

For an 8 GB laptop in PowerShell, use the following starting point.

```powershell
$Data = 'D:\datasets\waymo_processed'
$Run = 'outputs/066-turbo'
python -m instantdrive train --data $Data --scene 066 --profile turbo960 --steps 41400 --layers --verify -o $Run
python -m instantdrive verify $Run
python -m instantdrive render $Run --camera 0 1 2 3 4 --width 960 -o "$Run/videos"
```

- `--verify` saves 15 Waymo or 18 nuScenes reference images. The separate `verify` process checks a newly loaded model. Use `--smpl-model PATH` only with a trusted, licensed neutral template and matching poses. The default learns deformation fields.
- Training without a body template can reuse prepared inputs via `--input-cache PATH`. Keep this private folder outside the input sequence and output directory. The optimizer still starts from scratch.
- `train.json` records `updates_verified`, `pixel_sampling`, `training_sec`, `wall_sec` through checkpoint save and `wall_with_layers_sec` when available. Full evaluation and video creation are separate. The [benchmark notes](docs/validation-v0.3.0.md) distinguish measured machines and cache conditions.

### Raw data and six-camera scenes

Use [preprocessing](docs/preprocessing.md) for Waymo Perception v1 TFRecords or nuScenes v1.0 keyframes. Both converters require a separately acquired SegFormer-B5 checkpoint. Skip the first command if you already converted the scene.

```bash
python -m instantdrive preprocess nuscenes --data /datasets/nuscenes --scene scene-0655 --segformer /models/segformer.b5.1024x1024.city.160k.pth -o data/processed
python -m instantdrive train --data data/processed --scene scene-0655 --profile turbo960 --steps 41400 --layers --verify -o outputs/mini-0655-turbo
python -m instantdrive verify outputs/mini-0655-turbo
python -m instantdrive render outputs/mini-0655-turbo --camera 0 1 2 3 4 5 --width 960 --evaluate data/processed --detailed-metrics --no-video -o outputs/mini-0655-turbo/metrics
```

nuScenes uses 2 Hz keyframes with a rear camera at index 5. Waymo uses 10 Hz with indices 0–4. Keep `input_validation.json`, camera poses and the XYZ-only `lidar/*.npy` files together. InstantDrive requires no separate DriveStudio or InstantGS checkout.

For a train-only subset, add `--holdout-every 5 --holdout-offset 2` to `preprocess`. The converter records the original frame indices in `split.json`. With authorized files, `--hmr2 /models/hmr2.ckpt` generates pose priors. Add `--smpl-model /models/SMPL_NEUTRAL.pkl --smpl-residual-knots 32` to `train` to learn offsets. Omit the input cache with SMPL or `--rigid-accessories`. See [motion options and label format](docs/smpl-residual.md) for examples.

## Edit a scene

The following commands run on a graphical workstation or headless server. They assume `outputs/066-quality` from the Bash example and vehicle 52 visible at frame 144. Use `layers/actors.csv` to find valid IDs, intervals and suggested camera views for your data.

```bash
L=outputs/066-quality/layers
python -m instantdrive render "$L" --camera 0 --frames 144 --hide 52 --images --no-video -o outputs/066-hide
python -m instantdrive compose "$L" --move 52 0 -0.85 0 --yaw 52 -5 --frame 144 -o outputs/066-moved
python -m instantdrive export-motion "$L" --frames 0 55 144 --only 52 -o outputs/066-track
```

On a CUDA desktop with Tk, open the source layers with `python -m instantdrive edit outputs/066-quality/layers --actor 52 --camera 0 --frame 144`. Save a new complete copy with **Ctrl+S** or save just the edit log with **Ctrl+Shift+S**. Reopen the same source layers and use **Ctrl+O** to replay the log.

Keep all of `layers/` together. `static.ply` uses world coordinates, `actors/*.ply` use local coordinates, and `dynamic.ply` captures only one frame. For motion use the tracks and sidecars or bake a sequence with `export-motion`. The [editing guide](docs/editing.md) covers keyframes, brushes, visibility, moving between machines and limits around occlusions.

## Profiles and evaluation

| Profile | Training width | Updates | Initial static points, up to | Total point limit |
| --- | ---: | ---: | ---: | ---: |
| `quality` | 960 | 41,400 | 900,000 | 3,600,000 |
| `turbo960` | 960 | 41,400 | 597,000 or 948,000 | 1,015,000 or 1,845,000 |
| `turbo960 --speed-priority` | 960 | 41,400 | 542,000 or 866,000 | 845,000 or 1,580,000 |
| `fast960` | 960 | 41,400 | 596,000 or 840,000 | 880,000 or 1,390,000 |
| `quality8` | 960 | 41,400 | 900,000 | 2,000,000 |
| `laptop` | 640 | 16,000 | 300,000 | 1,050,000 |
| `compact` | 480 | 10,000 | 185,000 | 640,000 |

`auto` chooses `quality` at 13 GiB free, `laptop` from 5,000 MiB, or `compact` from 3,100 MiB. Manual checks use the free memory at startup. The two point limits in a row reflect dense vs. sparse tracks. A smaller fallback applies to `turbo960` on a crowded desktop. See [deployment](docs/deployment.md) for thresholds.

Use `render --images --no-video` for PNGs, `--frames 0 10 20` to select timestamps, and `--offset 1` for a one-metre shift to the right. `--evaluate` measures uncompressed renders against undistorted original views. It rejects nonzero shifts. `--detailed-metrics` adds per-frame CSV, static and human PSNR and luminance SSIM.

## Processed Waymo data

Bring your own legally obtained [Waymo data](https://waymo.com/open/) in the [DriveStudio five-camera format](https://github.com/ziyc/drivestudio/blob/main/docs/Waymo.md). Training starts at the processed scene directory. The reader accepts both raw and gzip-compressed per-frame LiDAR files without modifying them.

```text
waymo_processed/
  000/
    ego_pose/000.txt
    extrinsics/0.txt
    intrinsics/0.txt
    images/000_0.jpg
    lidar/000.bin
    sky_masks/000_0.png
    fine_dynamic_masks/all/000_0.png
    fine_dynamic_masks/human/000_0.png
    instances/instances_info.json
    humanpose/smpl.pkl
  066/
    lidar/000.bin.gz
    ...
```

- Frames must be contiguous and zero based. Cameras 0–4 are front, front-left, front-right, side-left and side-right. Each calibration is shared across a camera's frames. We read the actual image dimensions.
- Each legacy LiDAR record contains 14 float32 values. Columns 3–5 are the ego-frame XYZ return in metres, using zero-based indexing. Pose matrices are 4×4. Intrinsics are `fx fy cx cy k1 k2 p1 p2 k3`.
- `dynamic_masks/all` is the fallback for `fine_dynamic_masks/all`. The matching `human` directory is optional. At least one moving object with visible LiDAR or an eligible pose prior is required. The loader reports unused tracks.
- Pedestrians and cyclists use a learned time-dependent deformation by default. A licensed neutral SMPL model and a matching `humanpose/smpl.pkl` enable optional articulated pedestrians via `--smpl-model /secure/SMPL_NEUTRAL.pkl`. Keep both files private. Only use trusted pickle files and trusted checkpoints. The default path does not open pose pickles.

## Troubleshooting

- If the compiler is missing, run `python -m instantdrive build --verbose` and check the active Python, `CUDA_HOME`, `nvcc` and host compiler. Use a short ASCII checkout/build path on Windows.
- GPU memory includes PyTorch allocations, CUDA driver allocations and other applications. Reduce the profile, avoid concurrent jobs on the same card and use a new output folder after a failed run.
- Keep enough host RAM for decoded RGB, masks and depth. A 32 GB system is recommended for the example sequences. Close unrelated workloads or reduce `--workers` if CPU or disk load is high.
- An input mismatch is fatal if an existing `input_validation.json` disagrees with the observed frame, image or LiDAR counts. Do not mix annotations or calibration from different sequences.

## Attribution and scope

See [NOTICE](NOTICE), the [Apache-2.0 license](LICENSE) and [DriveStudio's MIT notice](licenses/DriveStudio.txt). If you use this work for research, please acknowledge [InstantGS](https://github.com/jonggul2/InstantGS#citation) and [DriveStudio](https://github.com/ziyc/drivestudio#citation).

This project distributes source code. Waymo and nuScenes data, third-party models, SMPL templates, pose annotations, trained scenes and evaluation media are excluded. Respect the applicable dataset and [SMPL model terms](https://smpl.is.tue.mpg.de/modellicense.html), including for derived artifacts.
