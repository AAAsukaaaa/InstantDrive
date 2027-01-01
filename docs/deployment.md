# Deployment and reconstruction

[Home](../README.md) · [中文](deployment.zh-CN.md) · [Editing](editing.md) · [Preprocessing](preprocessing.md) · [Results](validation-v0.3.0.md) · [Earlier measurements](benchmarks.md)

Use a fresh environment, build the extension, run the GPU checks, then fit and reload a real sequence. All commands assume the repository root unless a different path is shown. Replace example paths and GPU indices with your own.

## Requirements

| Component | Reference setup |
| --- | --- |
| Platform | Linux x86-64 or Windows x64. Each training process uses one NVIDIA GPU |
| GPU | Compute capability ≥ 8.0. Both the 4060 Laptop and 4090 builds here use 8.9 |
| Python | 3.11 recommended. The package accepts 3.10 through 3.12 |
| PyTorch | 2.7.0 from the cu128 wheel index |
| Native build | NVIDIA driver, CUDA Toolkit 12.8 including `nvcc` and headers, GCC/G++ 12 on the reference Linux system, or MSVC v143 with C++ desktop tools and a Windows SDK |
| Host memory and disk | 32 GB RAM is a useful starting point for these examples. Reserve disk space for source data, compilation, checkpoints, layers, optional caches and videos |
| GUI only | Python with Tk, Pillow, a CUDA-capable desktop and a working display |

[Package requirements](../pyproject.toml) and [reference dependency versions](../requirements.txt) are tracked together. Optional `isal` accelerates some gzip reads. Check `nvidia-smi` for the driver and `nvcc --version` for the local toolkit. Both are needed for a normal source build.

## 1. Install from source

### Linux

```bash
nvidia-smi
nvcc --version
gcc --version
g++ --version
git clone https://github.com/AAAsukaaaa/InstantDrive.git
cd InstantDrive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
```

If multiple compilers or CUDA toolkits are installed, choose the right ones for this shell. Check each path before using this example.

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export INSTANTDRIVE_BUILD_DIR="$PWD/.work/extension"
export MAX_JOBS=4
```

### Windows PowerShell

Install the Visual Studio 2022 Build Tools C++ workload. Start PowerShell from the x64 Native Tools Command Prompt if automatic detection fails. Use a short path for the repository and the extension cache.

```powershell
nvidia-smi
nvcc --version
git clone https://github.com/AAAsukaaaa/InstantDrive.git
Set-Location InstantDrive
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
```

If activation is unavailable, invoke `.\.venv\Scripts\python.exe` for every Python command. For a non-default toolkit, adapt these session variables.

```powershell
$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:CUDA_PATH = $env:CUDA_HOME
$env:PATH = "$env:CUDA_HOME\bin;$env:PATH"
$env:INSTANTDRIVE_BUILD_DIR = "$PWD\.work\extension"
$env:MAX_JOBS = '3'
```

## 2. Verify imports, compilation and CUDA

```sh
python -c "import sys,torch,instantdrive as m; print(sys.executable, m.__version__, m.__file__); print(torch.__version__,torch.version.cuda,torch.cuda.is_available())"
python -m pip check
python -m instantdrive --help
python -m unittest discover -s tests -v
```

The import path should point into the desired checkout or installed package. Default discovery skips hardware integration tests. With a free GPU, run the following commands.

```sh
python -c "import torch; print(torch.cuda.get_device_name(),torch.cuda.get_device_capability(),torch.cuda.mem_get_info())"
python -m instantdrive build --verbose
python -m instantdrive build
```

A second call should load a cached extension. The cache key incorporates the packaged native sources, Python ABI, PyTorch, CUDA and target architecture. Its default root is `~/.cache/instantdrive`. Set `MAX_JOBS=2` if compiler memory is tight. Use `build --rebuild` after changing toolchains.

When a machine has a toolkit and CUDA-enabled PyTorch but its GPUs are busy, a known target architecture can be precompiled with the GPUs hidden. This example targets the two GPUs listed above. Choose the architecture of the deployment device.

```bash
CUDA_VISIBLE_DEVICES="" python -m instantdrive build --arch 8.9
```

Precompilation alone does not exercise GPU kernels. The following tests construct small synchronized scenes in a temporary directory and check training, reloading, CUDA operators and editing without a licensed dataset. Run them when the selected GPU is free.

```bash
CUDA_VISIBLE_DEVICES=0 INSTANTDRIVE_TEST_CUDA=1 python -m unittest discover -s tests -v
```

Use this command in PowerShell.

```powershell
$env:INSTANTDRIVE_TEST_CUDA = '1'
python -m unittest discover -s tests -v
Remove-Item Env:\INSTANTDRIVE_TEST_CUDA
```

### Wheel deployment

```bash
python -m pip wheel --no-deps --no-build-isolation . -w dist
python -m pip install --no-deps dist/instantdrive-0.4.0-py3-none-any.whl
python -m pip check
```

Install the wheel in a fresh environment with the runtime dependencies already installed and adapt its filename to the generated version. Verify imports outside the source tree. The wheel includes C++/CUDA source, Python modules and license files. Compile the extension on the target system.

### Reproduce v0.3.0 with the archived wheel

For v0.4.0, [download and install the release wheel](../README.md#install) or use the source installation above. The older wheel predates the [motion and holdout options](smpl-residual.md).

Download the wheel and `SHA256SUMS` from [v0.3.0](https://github.com/AAAsukaaaa/InstantDrive/releases/tag/v0.3.0) into one fresh directory. With CUDA-enabled PyTorch already installed, verify the file and install the wheel from that directory. Run outside a cloned source tree to check the installed package.

```sh
python -c "import hashlib,pathlib; p=pathlib.Path('instantdrive-0.3.0-py3-none-any.whl'); a=hashlib.sha256(p.read_bytes()).hexdigest(); assert a==pathlib.Path('SHA256SUMS').read_text().split()[0]; print(a)"
python -m pip install ./instantdrive-0.3.0-py3-none-any.whl
python -m pip check
python -m instantdrive build
```

The wheel contains portable source. CUDA compilation still uses your local toolkit and host compiler. Use the source checkout for tests, sample edits and scripts under `tools/`.

### Upgrade an existing checkout

Keep the environment and current outputs until a new run verifies. Use a clean source checkout. For v0.4.0 use the current source and save the output of `git rev-parse HEAD` for reproducibility. If you have local changes, use a separate working tree or clone. From the selected source root and an activated CUDA environment, run the following commands.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -c "import instantdrive as x; print(x.__file__); assert x.__version__=='0.4.0'"
python -m instantdrive build --arch 8.9
```

The example target is Ada. Omit `--arch 8.9` for automatic selection on a different visible GPU. Version 0.4.0 packages its CUDA headers and uses `setuptools>=77.0.3,<81`. Existing five-camera inference checkpoints retain their format. An input cache may require one fresh preparation. A complete output directory is never reused for a new fit.

### Choose a data path

- Already have a five-camera DriveStudio sequence such as `waymo_processed/066/images/`? Skip conversion and use the Waymo check below.
- For a Waymo v1 TFRecord, install `python -m pip install "protobuf>=4.25,<7" "google-crc32c>=1.5,<2"`. With dependencies resolved you can also install `".[waymo]"`. For faster legacy gzip decoding, `python -m pip install "isal>=1.7,<2"` is optional.
- Both raw converters need a user-supplied SegFormer-B5 checkpoint. Read [preprocessing](preprocessing.md) for layout, versions and commands. Do not add the checkpoint or dataset to Git. For nuScenes, the converted folder carries its own six-camera metadata. Use the next example after conversion and skip the five-camera count check.

```bash
N=data/processed
S=scene-0655
R=outputs/mini-0655-turbo
python -m instantdrive train --data "$N" --scene "$S" --profile turbo960 --steps 41400 --verify --layers -o "$R"
python -m instantdrive verify "$R"
python -m instantdrive render "$R" --camera 0 1 2 3 4 5 --width 960 --evaluate "$N" --detailed-metrics --no-video -o "$R/metrics"
```

These commands run one 2 Hz scene at 960 × 540. Default `quality` starts with 649 warmup steps. Use `--profile quality --full-resolution` for a larger, full-width model. The [results](validation-v0.3.0.md) compare time, image quality and range error.

### Optional pose and cart models

Basic Waymo and nuScenes reconstruction needs no human model. For HMR2 supply a trusted local ViT-H checkpoint during conversion. For SMPL training, provide a licensed neutral template and a matching pose file. Use a separate output for each split. Do not reuse `--input-cache` with `--smpl-model` or `--rigid-accessories`. Keep datasets, weights, landmark labels and generated scenes outside Git. See [motion models](smpl-residual.md) for constraints and commands. On an 8 GB GPU begin with `turbo960` and reduce `--batch` and `--pose-batch` if converting locally. The HMR2 checkpoint itself must fit in memory.

## 3. Check processed Waymo inputs

```text
waymo_processed/
  000/
  066/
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
```

Pass the directory containing `000` and `066` to `--data` and supply `--scene 066`, or point `--data` directly at the leaf directory containing `ego_pose` and omit the scene argument. Frame numbers start at 000 and must be contiguous.

Each timestamp needs an ego pose, five calibrated camera images, sky and moving-object masks and a LiDAR frame. Per-camera extrinsics and per-frame poses are 4×4 matrices. Intrinsic files use `fx fy cx cy k1 k2 p1 p2 k3`. Each legacy LiDAR record has 14 float32 values. Zero-based columns 3–5 are the ego-frame XYZ return in metres. Both `.bin` and `.bin.gz` are accepted. The built-in converter writes XYZ-only `.npy` arrays with `input_validation.json`.

The loader prefers `fine_dynamic_masks/all` and falls back to `dynamic_masks/all`. The corresponding `human` folder is optional. Image sizes determine the resized intrinsics. At least one moving track must have usable returns or an eligible body prior. If present, `input_validation.json` must agree with the observed counts.

Run this input check before training. It verifies paths and counts. Full decoding and calibration checks occur during training.

```bash
export DATA=/datasets/waymo_processed
python - <<'PY'
from pathlib import Path
from os import environ
from instantdrive.waymo import resolve_scene, mask_folder
for s in ('000', '066'):
    root = resolve_scene(Path(environ['DATA']), s)
    n = len(list((root/'ego_pose').glob('*.txt')))
    total = len(list((root/'images').glob('*.jpg')))
    assert n >= 2 and total == n * 5, (root, n, total)
    print(root, n, total, mask_folder(root))
PY
```

The example sequences have 198 and 199 timestamps, corresponding to 990 and 995 images. Scene IDs are local preprocessing indices.

## 4. Train, verify and score

### Single server GPU

Use `nvidia-smi` to select an available GPU. Adjust `--workers` for the available CPU cores. The following configuration starts at the requested resolution on the first update.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export DATA=/datasets/waymo_processed
BASE="outputs/quality_$(date +%Y%m%d_%H%M%S)"
for S in 000 066; do
  RUN="$BASE/$S"
  python -m instantdrive train --data "$DATA" --scene "$S" --profile quality \
    --full-resolution --steps 41400 --workers 32 --seed 0 --layers --verify -o "$RUN" || break
  python -m instantdrive verify "$RUN" || break
  python -m instantdrive render "$RUN" --camera 0 1 2 3 4 --width 960 \
    --evaluate "$DATA" --detailed-metrics --no-video -o "$RUN/metrics" || break
done
```

For comparison with an articulated-body run, add `--smpl-model /path/to/SMPL_NEUTRAL.pkl` to `train` and provide matching `humanpose/smpl.pkl` files for every sequence. The reference 066 setup uses six SMPL actors. With the flag omitted, nonrigid actors use learned deformation fields. Compare `tracked_by_model` across runs. Keep all model templates, pose pickles, data and scene outputs private. Load only trusted files.

### Windows, 8 GB GPU

```powershell
$Data = 'D:\datasets\waymo_processed'
$Base = 'outputs/turbo_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
foreach ($S in '000', '066') {
    $Run = Join-Path $Base $S
    python -m instantdrive train --data $Data --scene $S --profile turbo960 --steps 41400 --workers 12 --seed 0 --layers --verify -o $Run
    if ($LASTEXITCODE) { throw "Training failed for $S" }
    python -m instantdrive verify $Run
    if ($LASTEXITCODE) { throw "Reload failed for $S" }
    python -m instantdrive render $Run --camera 0 1 2 3 4 --width 960 --evaluate $Data --detailed-metrics --no-video -o "$Run/metrics"
    if ($LASTEXITCODE) { throw "Evaluation failed for $S" }
}
```

### Profiles and caching

- `quality` checks for 12,000 MiB free, `quality8` 5,700 MiB, `turbo960` 5,100 MiB and `fast960` 4,600 MiB. Other processes can affect available memory after startup. `turbo960` adjusts its budget with track density and available memory, reducing static capacity in sparse scenes below 5,500 MiB.
- `--full-resolution` removes reduced-resolution warmup without changing the profile's target width. `quality` and `quality8` normally start with 649 reduced-width updates. `turbo960` and `fast960` already use the full grid. Add `--speed-priority` only to `turbo960`.
- Use `--input-cache /path/to/private-cache` for repeated fits without SMPL. Use a trusted cache outside the data and output directories. The key includes paths, sizes, modification times, seed, dimensions and decoding settings. Pick a new cache if source contents change without a corresponding metadata change. The optimizer still starts from scratch.
- `--max-actor-scale 0.65` limits the standard deviation along each actor Gaussian axis to 0.65 metres. This can change quality. You can also adjust a small selection in the editor after training.

### Check RGB memory and training progress

`--profile turbo960 --rgb-storage auto` selects lossless packing on devices up to 12 GiB, or if raw targets would leave less than 8 GiB free at startup. Other devices keep raw RGB. Use `--rgb-storage packed` to request the memory-saving path on a larger GPU. A camera stack that would grow when packed stays raw. The `raw` override needs enough memory for all targets. These overrides apply only to `turbo960`. An 8 GB GPU is generally best left on `auto`. With `--verify` each packed stack is decoded and checked against the original bytes.

```sh
python -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf8')); print({k:d[k] for k in ('rgb_storage','packed_frames','checked_rgb_frames','raw_rgb_bytes','target_rgb_bytes','peak_allocated_bytes','updates_verified','finite_faults')})" outputs/mini-0655-turbo/train.json
```

`peak_allocated_bytes` counts PyTorch allocations. Check board memory separately with `nvidia-smi`. A low free-memory check, a CUDA out-of-memory error and an old contributor-capacity error have different causes. For the last one, upgrade and recompile as described [here](contributor-overflow.md). Retain the original point budget for the retest.

## 5. Validate the result

| Artifact | What to check |
| --- | --- |
| `scene.json` and `settings.json` | Camera calibration, observed tracks, actual optimizer options, schedule, seed |
| `train.json` | `training_width=960`, `updates_verified=steps=41400`, `finite_faults=0`, `distinct_views=all_views`. Under a strict full-resolution run, `pixel_sampling.warmup_views=0` |
| `model.pt` | Self-contained inference checkpoint. Training resume is unsupported |
| `reference.npz` and `verify.json` | `train --verify` saves reference renders. Run `verify` separately. Expect 15 views for five cameras or 18 for six, with a worst per-view RGB MAE below 0.0001 |
| `layers/` | `static.ply`, `actors/`, `actors.csv`, `layers.json`, `environment.pt` and a single `dynamic.ply` snapshot |
| `metrics/render.json` and `metrics/frame_metrics.csv` | Original-view results per scene, camera and frame |

Use `training_sec` for the synchronized optimization loop, `wall_sec` for CLI start through the checkpoint, and `wall_with_layers_sec` for start through layer export. These intervals overlap. The three reference renders per camera from `--verify` are saved after the checkpoint. Their cost is included in `wall_with_layers_sec` only. Independent verification, first compilation, rendering and full evaluation have separate costs.

With `RUN` set to the 066 directory, export videos, individual PNGs or a laterally shifted view.

```bash
python -m instantdrive render "$RUN" --camera 0 1 2 3 4 --width 960 -o "$RUN/videos"
python -m instantdrive render "$RUN" --camera 0 --frames 0 144 198 --images --no-video -o "$RUN/stills"
python -m instantdrive render "$RUN" --camera 0 --width 960 --offset 1 -o "$RUN/right_1m"
```

A positive offset moves the entire rig to the right in metres. `--evaluate` requires zero offset. Original-view metrics are computed before image quantization and encoding. The MP4 writer pads odd heights by one row.

## Troubleshooting

| Symptom | Resolution |
| --- | --- |
| Missing CLI option | Print the imported path and package version. Check whether an older wheel shadows the desired checkout |
| No `nvcc`, `cl.exe` or host compiler | Check PATH and toolkit variables in this terminal. Run `build --verbose` |
| Interrupted build | Check for other builds, lower `MAX_JOBS` and use a fresh `INSTANTDRIVE_BUILD_DIR` |
| Insufficient memory | Check other GPU workloads. Explicitly select a free card or use `turbo960`. Worker count affects CPU preparation |
| Missing files | Check the leaf scene directory, contiguous frame IDs, image and mask counts, calibration and validation record |
| Missing references | Keep the matching `reference.npz` from `train --verify` alongside `model.pt` |
| No display | Use [headless editing](editing.md) or transfer the whole layer folder to a CUDA workstation |
| Output already exists | Choose a new directory for each run, edit, render or export |
