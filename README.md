# InstantDrive

[简体中文](README.zh-CN.md) · [Installation](#installation) · [Input layout](#processed-waymo-data) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Editing](#editable-960-pixel-scenes)

InstantDrive reconstructs a moving street scene from synchronized five-camera Waymo images, LiDAR and annotated object tracks. A single GPU jointly fits the background, moving vehicles, deformable pedestrians and cyclists, camera corrections, a sky cube and photometric residuals. The resulting `model.pt` renders in a fresh process without the dataset or either upstream repository.

The project builds on [InstantGS](https://github.com/jonggul2/InstantGS) and [DriveStudio](https://github.com/ziyc/drivestudio). Its CUDA sources and inference code ship in this repository. A preprocessed scene and a local NVIDIA toolchain are required.

## Installation

Use a fresh environment. The reference setup uses CPython 3.11, PyTorch 2.7.0 with CUDA 12.8, CUDA Toolkit 12.8 including `nvcc`, a compatible NVIDIA driver and one NVIDIA GPU with compute capability 8.0 or newer. Install GCC/G++ 12 on Linux, or Visual Studio 2022 Build Tools with MSVC v143, the C++ workload and Windows SDK on Windows x64. Check `nvidia-smi` and `nvcc --version` before building. A CUDA-enabled PyTorch wheel supplies runtime libraries. Compiling this project also needs the toolkit headers and compiler.

```sh
git clone https://github.com/AAAsukaaaa/InstantDrive.git
cd InstantDrive
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. On Windows the x64 Native Tools command prompt also works with `.venv\Scripts\activate.bat`.

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m instantdrive build --verbose
python -m unittest discover -s tests -v
```

Set `CUDA_HOME` to the toolkit root when multiple versions are installed. On Windows, also set `CUDA_PATH` to the same directory and put its `bin` directory first on `PATH`. Point `CC` and `CXX` to your host compilers on Linux if necessary. Use `MAX_JOBS=2` to reduce build memory. Build artifacts go to `~/.cache/instantdrive` or `INSTANTDRIVE_BUILD_DIR`. The first training or rendering command builds the extension automatically if needed. Rebuild explicitly with `python -m instantdrive build --rebuild` after a toolchain change.

### GPU smoke test without Waymo data

Set `INSTANTDRIVE_TEST_CUDA=1` in your shell and run the tests again. The optional tests build a synthetic five-camera sequence in a temporary directory, run 1,600, 2,100 and 5,200 update smoke tests and check view coverage, independent reload, rendering, editable layers and the live CUDA buffers. They require no external data or body template.

```powershell
$env:INSTANTDRIVE_TEST_CUDA = "1"
python -m unittest discover -s tests -v
```

## Reconstruct a scene

Pass the dataset root and a numeric scene ID, or supply the scene folder directly. Choose a fresh output directory per run.

```sh
python -m instantdrive train --data /datasets/waymo_processed --scene 066 --output outputs/066 --verify
python -m instantdrive verify outputs/066
python -m instantdrive render outputs/066 --camera 0 1 2 3 4 --output outputs/066/views
```

PowerShell example for a laptop with 8 GB of VRAM

```powershell
python -m instantdrive train --data D:\datasets\waymo_processed\000 --profile laptop --output outputs\000 --verify
python -m instantdrive verify outputs\000
python -m instantdrive render outputs\000 --camera 0 --frames 0 50 100 --images --no-video --output outputs\000\stills
```

`--verify` writes reference renders after the model has been saved. `verify` reloads the model in a separate invocation, renders all five cameras at the start, middle and end and checks normalized RGB errors. `train.json` reports input coverage, point count, GPU updates, memory and timing. `scene.json` lists the retained tracks and tracks without usable observations. `settings.json` records the run settings. `model.pt` is an inference model. Training resume is not supported.

| Profile | Training width | Updates | Initial static points, up to | Total point limit |
| --- | ---: | ---: | ---: | ---: |
| `quality` | 960 | 41,400 | 900,000 | 3,600,000 |
| `turbo960` | 960 | 41,400 | 597,000 or 948,000 | 1,015,000 or 1,845,000 |
| `turbo960 --speed-priority` | 960 | 41,400 | 542,000 or 866,000 | 845,000 or 1,580,000 |
| `fast960` | 960 | 41,400 | 596,000 or 840,000 | 880,000 or 1,390,000 |
| `quality8` | 960 | 41,400 | 900,000 | 2,000,000 |
| `laptop` | 640 | 16,000 | 300,000 | 1,050,000 |
| `compact` | 480 | 10,000 | 185,000 | 640,000 |

`auto` selects a profile using free GPU memory at startup. It prefers `quality` from 13 GiB free, `laptop` from 5,000 MiB and `compact` from 3,100 MiB. These thresholds are estimates for sequences of about 200 frames. Every preset uses every frame and all five cameras. Choose `compact` to leave additional margin for other applications. Each GPU process owns one scene. Use `CUDA_VISIBLE_DEVICES` to select the GPU.

### Editable 960-pixel scenes

`turbo960` prioritizes reconstruction quality by default. Add `--speed-priority` for a smaller static seed budget, tighter screen bounds and less frequent higher-order SH and spatial loss updates. Both modes retain all five native images at every timestamp, 41,400 optimizer updates, the same actor caps and editable exports. Expect a trade-off in fine background detail and structural similarity.

Use `turbo960` to fit all five cameras at native width for 41,400 optimizer updates and save independent layers. The training grid is 960 × 640 for the three forward cameras and 960 × 443 for the two side cameras on the Waymo examples. The profile needs at least 5,100 MiB free. It uses the larger background budget with up to eight tracks, fewer than 32,000 actor points and at least 5,500 MiB free. In the 5,100–5,499 MiB range a scene with few moving objects keeps its usual camera and loss schedule with fewer static points. Both modes pack camera targets reversibly on the GPU and expand the current batch on demand. Training with `--verify` also checks every packed image byte for byte. Other profiles accept `--layers`. Use `--no-layers` to keep just the inference checkpoint.

```bash
python -m instantdrive train --data /datasets/waymo_processed --scene 066 --profile turbo960 -o outputs/066_turbo --verify
python -m instantdrive verify outputs/066_turbo
python -m instantdrive edit outputs/066_turbo/layers --actor 52 --camera 0 --frame 0
python -m instantdrive export-motion outputs/066_turbo/layers --frames 0 55 144 --only 52 -o outputs/motion52
```

For objects that will be moved later, `train --max-actor-scale 0.65` optionally caps each principal-axis standard deviation of tracked Gaussians at 0.65 metres. The same bound applies during initialization and CUDA updates. Static points are unaffected by this bound. A small cap can leave gaps between sparse observations. Omit the flag for the profile defaults.

The desktop editor uses Tk, Pillow and the CUDA renderer. Pick a track to change its translation, heading or visibility. Add keyframes to animate local changes to its trajectory. Right-click to brush the static world. Switch to the selected-object view to brush only that actor in local coordinates. **Ctrl+S** saves a copy, a replayable changes file and a new editable layer directory. **Ctrl+Shift+S** saves only the JSON. To keep adjusting the same edit, open the original layers and press **Ctrl+O**, or use `edit <layers> --changes <json>`. A vehicle can permanently obscure the background. Moving it may reveal missing or contaminated geometry.

For a headless workflow, export a previous checkpoint, move a vehicle and render a frame. Use a fresh path for each output. Track IDs vary by scene.

```bash
python -m instantdrive export-layers outputs/066 -o outputs/layers066 --frame 0
python -m instantdrive compose outputs/layers066 --move 52 0 -1.65 0 --yaw 52 -12 --frame 0 -o outputs/changed
python -m instantdrive render outputs/changed --images --no-video --frames 0 --camera 0 -o outputs/preview
```

Use `export-motion` to write a fresh folder of world-space Gaussian PLY files, with track ranges in `sequence.json`. Omit `--only` to include every active actor. Omit `--frames` for the whole sequence, which may use several GB. You can supply an editor `--changes` file. The sequence stores snapshots. To propagate changes to future frames, edit the source layers.

Keep the entire layer directory. `static.ply` is in world coordinates and `actors/*.ply` are in object coordinates. `actors/*.json` contain poses and visibility. `dynamic.ply` is a world-space snapshot of one frame. Recomposition uses the local files, temporal color, motion, sky, cameras and SH layout. See the [editing guide in Chinese](docs/editing.zh-CN.md) and [representation details](docs/architecture.md#editable-checkpoints). When layers are enabled, `train.json` reports `wall_with_layers_sec` in addition to training and checkpoint time. Optional accelerated gzip decoding is available with `python -m pip install --no-build-isolation -e ".[gzip]"`.

### Full-width training on 8 GB cards

For editable native 960-pixel results, use `--profile turbo960`. The latest eight RTX 4060 Laptop runs on 000 and 066 took 40.57–52.93 s for 41,400 training updates. With prepared inputs cached, the detail mode produced layers in 59.90 s and 59.33 s. With `--speed-priority`, the corresponding times were 48.75 s and 46.99 s. Uncached reads and the first build take extra time. See [all results, including uncached runs](docs/benchmarks.md#editable-960-pixel-scenes).

On the RTX 4060 Laptop GPU, `fast960` took 57.82 s on scene 000 and 57.62 s on scene 066 from CLI startup through saving, with input caching off. Peak sampled board usage was 5,618 and 4,740 MiB. RGB PSNR was 1.07 and 0.93 dB below the server runs on the same output grid. The slower `quality8` preset narrowed those gaps to 0.27 and 0.19 dB. See [960-pixel results](docs/benchmarks.md#960-pixels-on-the-rtx-4060-laptop-gpu) for the full comparison.

Choose `--profile fast960` for full images on all 41,400 updates. All five cameras and all timestamps remain in the training set. On the reference Waymo scenes the forward cameras use 960 × 640 and the side cameras use 960 × 443. The two point limits in the table are chosen before fitting from the actor load and free memory. The `open` variant has at most eight tracks, fewer than 32,000 actor points and at least 5,300 MiB free. The `busy` variant reserves more time for motion and uses less memory. The selected budget and optimizer appear in `settings.json`.

```powershell
$Data = 'D:\datasets\waymo_processed'
python -m instantdrive train --data $Data --scene 066 --profile fast960 --output outputs\066_960 --verify
python -m instantdrive verify outputs\066_960
python -m instantdrive render outputs\066_960 --camera 0 1 2 3 4 --evaluate $Data --output outputs\066_960\views
```

The higher-detail `quality8` mode uses the original 649-update half-resolution warmup, the longer two-view phase and a 2-million-point ceiling. It takes longer and consumes more memory. `fast960` checks for at least 4,600 MiB free and `quality8` checks for 5,700 MiB. Large or unusually dense scenes may need more. The original `auto` choices remain unchanged.

For repeated fits, optionally append `--input-cache D:\cache\instantdrive` to the train command. The first run builds local prepared inputs and may take longer. Further runs reuse untrained inputs including packed masks and depth rays. The initial point sample is cached separately by seed, voxel size and point budget. Provision several GB per scene and input configuration, use a new run path and keep this cache private. Cache keys rely on file paths, sizes and timestamps. If you preserve all three while changing the input, use a fresh cache folder. Caching is disabled by default and unavailable with `--smpl-model`.

Inspect `train.json` for `updates_verified`, `pixel_sampling`, `input_cache`, `training_sec` and `wall_sec`. Run `build` once before timing. Wall time runs from command initialization through model save. Post-fit verification and video export are timed separately. The 60-second target depends on the scene, GPU power limit and other desktop loads. See [memory layout and update schedule](docs/architecture.md#memory-and-time-on-a-laptop).

Use `--steps` (at least 1,600) to change the update count, `--workers` to tune CPU decoding, `--seed` to set the initialization seed and `--decode pil` to request Pillow RGB resizing. The default uses reduced JPEG decoding. CUDA operations can produce small run-to-run differences.

For a fast 640-pixel preview, use `--profile laptop --steps 8000`. On an 8 GB RTX 4060 Laptop GPU the two test scenes took 19.17 and 24.53 seconds from startup to the saved model. The default 16,000-step laptop preset took 27.12 and 34.77 seconds and retained more detail. See [measurements at matched resolution](docs/benchmarks.md#faster-previews-on-the-rtx-4060-laptop-gpu) for memory, accuracy and timing boundaries.

### Rendering and evaluation

```sh
python -m instantdrive render outputs/066 --camera 0 1 2 3 4 --evaluate /datasets/waymo_processed --output outputs/066/eval
python -m instantdrive render outputs/066 --camera 0 --offset 1.0 --width 960 --output outputs/066/shift
```

To reproduce the detailed original-camera metrics, keep the offset at zero and include every requested camera.

```bash
python -m instantdrive render outputs/066 --width 960 --camera 0 1 2 3 4 --evaluate /datasets/waymo_processed --detailed-metrics --no-video -o outputs/066/metrics
```

This writes per-frame `frame_metrics.csv` and per-camera and pooled scores in `render.json`. Static, dynamic and human RGB PSNR pool squared errors by pixel count. Luminance SSIM uses valid 11 × 11 Gaussian windows. Empty regions have no score. Check `layers/actors.csv` for each instance ID, frame intervals and a suggested viewing camera before editing.

`render` writes one MP4 per requested camera at 10 fps by default and records native image sizes in `render.json`. Video encoding pads an odd final row. Use `--images --no-video` for lossless PNG frames, `--frames 0 10 20` to select timestamps, or `--no-video --evaluate ROOT` for metrics only. `--offset` shifts the entire camera rig along the original forward camera's right axis in metres. `--evaluate` measures original-view RGB reconstruction with undistorted inputs. It rejects nonzero offsets. [Metric definitions and timing boundaries](docs/benchmarks.md).

## Processed Waymo data

Bring your own legally obtained [Waymo data](https://waymo.com/open/) in the [DriveStudio five-camera format](https://github.com/ziyc/drivestudio/blob/main/docs/Waymo.md). Raw TFRecord conversion is outside this package. The reader accepts both raw and gzip-compressed per-frame LiDAR files without modifying them.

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
- Each LiDAR record contains 14 float32 values. Columns 3–5 are the ego-frame XYZ return in metres, using zero-based indexing. Pose matrices are 4×4. Intrinsics are `fx fy cx cy k1 k2 p1 p2 k3`.
- `dynamic_masks/all` is the fallback for `fine_dynamic_masks/all`. The matching `human` directory is optional. At least one moving object with visible LiDAR or an eligible pose prior is required. The loader reports unused tracks.
- Pedestrians and cyclists use a learned time-dependent deformation by default. A licensed neutral SMPL model and a matching `humanpose/smpl.pkl` enable optional articulated pedestrians via `--smpl-model /secure/SMPL_NEUTRAL.pkl`. Keep both files private. Only use trusted pickle files and trusted checkpoints. The default path does not open pose pickles.

## Troubleshooting

- If the compiler is missing, run `python -m instantdrive build --verbose` and check the active Python, `CUDA_HOME`, `nvcc` and host compiler. Use a short ASCII checkout/build path on Windows.
- GPU memory includes PyTorch allocations, CUDA driver allocations and other applications. Reduce the profile, avoid concurrent jobs on the same card and use a new output folder after a failed run.
- Keep enough host RAM for decoded RGB, masks and depth. A 32 GB system is recommended for the example sequences. Close unrelated workloads or reduce `--workers` if CPU or disk load is high.
- An input mismatch is fatal if an existing `input_validation.json` disagrees with the observed frame, image or LiDAR counts. Do not mix annotations or calibration from different sequences.

## Attribution and scope

See [NOTICE](NOTICE), the [Apache-2.0 license](LICENSE) and [DriveStudio's MIT notice](licenses/DriveStudio.txt). If you use this work for research, please acknowledge [InstantGS](https://github.com/jonggul2/InstantGS#citation) and [DriveStudio](https://github.com/ziyc/drivestudio#citation).

This project distributes source code. Waymo data, third-party models, SMPL templates, pose annotations, trained scenes and evaluation media are excluded. Respect the applicable dataset and [SMPL model terms](https://smpl.is.tue.mpg.de/modellicense.html), including for derived artifacts.
