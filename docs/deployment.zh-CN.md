# InstantDrive 部署与重建

[项目主页](../README.zh-CN.md) · [英文版](deployment.md) · [场景编辑](editing.zh-CN.md) · [预处理](preprocessing.zh-CN.md) · [复测与计时](validation-v0.3.0.zh-CN.md) · [历史记录](benchmarks.md)

成功部署的标志是训练命令运行完毕、独立进程能重新加载检查点、五路或六路相机都能渲染，并且移动一个实例后可以保存新副本。下面从空环境走到这四项检查。已有项目可从第 3 节开始。

## 1. 确认机器与依赖

| 组件 | 实测或要求 |
| --- | --- |
| 系统 | Linux x86-64 或 Windows x64，训练用一张 NVIDIA GPU |
| GPU | 计算能力至少 8.0。4060 Laptop 和 4090 的目标架构为 8.9 |
| Python | 推荐 3.11。项目要求 3.10 到 3.12 |
| PyTorch | `2.7.0` 的 CUDA 12.8 轮子 |
| 本地编译 | 含 `nvcc` 与头文件的 CUDA Toolkit 12.8。Linux 使用 GCC/G++ 12，Windows 使用 Visual Studio 2022 Build Tools、MSVC v143 和 Windows SDK |
| 主机内存 | 示例序列建议 32 GB 或更多。大分辨率、缓存和同时运行多个进程会增加占用 |
| 磁盘 | 预留数据之外的扩展、检查点和输出空间。分层、完整编辑副本、输入缓存和逐帧 PLY 都会额外写盘 |
| 桌面编辑 | Python 能导入 Tk 和 Pillow，有本机图形桌面和 CUDA。纯命令行的分层、合成和轨迹导出不需要桌面 |

`nvidia-smi` 显示驱动及显卡状态。`nvcc --version` 检查实际编译器。请确认两条命令都能运行。安装 PyTorch 后还需要本机工具包以编译扩展。运行时依赖声明在 [pyproject.toml](../pyproject.toml)，参考版本在 [requirements.txt](../requirements.txt)。可选 `isal` 可加快部分 gzip 数据读取。

## 2. 安装

### Linux

在同一个 Bash 会话运行。若环境已有正确的 `nvcc` 和宿主编译器，可跳过下面的自定义路径。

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

有多个工具链时，按实际目录设置，先用 `command -v nvcc`、`command -v g++-12` 确认。下列路径为示例，只影响当前会话。

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export INSTANTDRIVE_BUILD_DIR="$PWD/.work/extension"
export MAX_JOBS=4
```

### Windows 11 / PowerShell

安装 Visual Studio 2022 Build Tools 的“使用 C++ 的桌面开发”工作负载和 Windows SDK。路径尽量短。遇到编译器检测问题，可从 x64 Native Tools Command Prompt 启动 PowerShell 再执行下列命令。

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

若 PowerShell 禁止激活脚本，可改用 `.\.venv\Scripts\python.exe` 执行每条 `python` 命令。无需更改系统执行策略。若 CUDA 安装在非默认路径，按实际值修改下面的设置。

```powershell
$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:CUDA_PATH = $env:CUDA_HOME
$env:PATH = "$env:CUDA_HOME\bin;$env:PATH"
$env:INSTANTDRIVE_BUILD_DIR = "$PWD\.work\extension"
$env:MAX_JOBS = '3'
```

## 3. 检查版本和编译扩展

```sh
python -c "import sys,torch,instantdrive as m; print(sys.executable, m.__version__, m.__file__); print(torch.__version__,torch.version.cuda,torch.cuda.is_available())"
python -m pip check
python -m instantdrive --help
python -m unittest discover -s tests -v
```

确认导入路径属于当前项目或目标环境。普通测试不需要 Waymo 数据，GPU 集成测试默认跳过。正式运行前，在有可用 GPU 的会话执行下面的命令。

```sh
python -c "import torch; print(torch.cuda.get_device_name(),torch.cuda.get_device_capability(),torch.cuda.mem_get_info())"
python -m instantdrive build --verbose
python -m instantdrive build
```

第二次构建应显示已编译模块路径。源码、Python ABI、PyTorch、CUDA 或目标架构改变时会产生新缓存。默认位置为 `~/.cache/instantdrive`。更换编译器后可以使用 `build --rebuild`。编译内存紧张时，将 `MAX_JOBS` 调小到 2。

### 空闲 GPU 暂时不可用时

已知目标机器是 4090 或 4060，可在 Linux 上先编译。下面的环境变量只对这一条命令生效。其他显卡应按实际计算能力指定。宿主、Python、CUDA 及 PyTorch 仍需与运行环境匹配。

```bash
CUDA_VISIBLE_DEVICES="" python -m instantdrive build --arch 8.9
```

这一步只确认编译和加载，不能替代实际训练。待 GPU 空闲后运行集成测试，在临时目录使用合成的五路和六路样例检验渲染、训练、保存、编辑和重载。

```bash
CUDA_VISIBLE_DEVICES=0 INSTANTDRIVE_TEST_CUDA=1 python -m unittest discover -s tests -v
```

Windows 下执行同样的测试。

```powershell
$env:INSTANTDRIVE_TEST_CUDA = '1'
python -m unittest discover -s tests -v
Remove-Item Env:\INSTANTDRIVE_TEST_CUDA
```

### 部署到另一台主机

可在源码根目录构建 wheel，安装时选择本次生成的文件名。它携带 Python 包、CUDA/C++ 源码与许可。目标机仍需本机工具链。若从源码切换到 wheel，建议在新的虚拟环境中安装依赖，并从源码树以外的目录验证导入位置。

```bash
python -m pip wheel --no-deps --no-build-isolation . -w dist
python -m pip install --no-deps dist/instantdrive-0.4.0-py3-none-any.whl
python -m pip check
```

### 用旧版发布包复现 v0.3.0

安装 v0.4.0 请参阅[正式版安装包下载与安装](../README.zh-CN.md#安装和验证)，也可按上方步骤从源码安装。旧版 wheel 不包含本次新增的[人体、留出帧和推车选项](smpl-residual.zh-CN.md)。

从 [v0.3.0 发布页](https://github.com/AAAsukaaaa/InstantDrive/releases/tag/v0.3.0) 将 wheel 和 `SHA256SUMS` 放到同一个新目录。先安装 CUDA 版 PyTorch，再切换到这个目录验证文件并安装。请在源码目录外检查导入位置。

```sh
python -c "import hashlib,pathlib; p=pathlib.Path('instantdrive-0.3.0-py3-none-any.whl'); a=hashlib.sha256(p.read_bytes()).hexdigest(); assert a==pathlib.Path('SHA256SUMS').read_text().split()[0]; print(a)"
python -m pip install ./instantdrive-0.3.0-py3-none-any.whl
python -m pip check
python -m instantdrive build
```

wheel 携带可移植源码，仍需本机 CUDA 工具链与 C++ 编译器。运行回归测试、编辑示例和 `tools/` 下的脚本时使用源码仓库。

### 从旧版升级

先保留旧环境与训练结果，在干净的源码目录中升级。部署 v0.4.0 时请使用当前源码，用 `git rev-parse HEAD` 记录实际提交，便于复现。有本地修改时，请用独立的工作树或新克隆的目录。激活已安装 CUDA 版 PyTorch 的环境后，在源码根目录执行以下命令。

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -c "import instantdrive as x; print(x.__file__); assert x.__version__=='0.4.0'"
python -m instantdrive build --arch 8.9
```

示例目标是 Ada 架构。其他显卡可在设备可见时省略 `--arch 8.9`，让程序自动选择架构。v0.4.0 的 wheel 包含 CUDA 头文件，构建工具使用 `setuptools>=77.0.3,<81`。旧版五相机推理模型仍可读取。升级后的输入缓存可能需要重新生成。训练请使用新的输出目录。

### 可选的人体和推车模型

基础重建无需人体权重。提取姿态时提供可信的 HMR2 ViT-H 权重，使用 SMPL 训练时提供已授权的中性模板和匹配的姿态文件。不同帧划分使用独立目录。指定 `--smpl-model` 或 `--rigid-accessories` 时关闭 `--input-cache`。数据、权重、推车标注和重建结果保存在本地。具体命令见[人体与推车教程](smpl-residual.zh-CN.md)。8 GB 显卡可先用 `turbo960` 训练。如在本机转换数据，可按显存降低 `--batch` 和 `--pose-batch`，但仍需为 HMR2 权重本身留出空间。

### 按数据来源选择入口

- 已有 `waymo_processed/066/images/` 这样的 DriveStudio 五路数据时，直接按下一节核对目录，场景号只出现一次。
- 处理 Waymo v1 TFRecord 时，另装 `python -m pip install "protobuf>=4.25,<7" "google-crc32c>=1.5,<2"`，也可在安装项目时选择 `".[waymo]"`。读取旧版压缩点云可选装 `python -m pip install "isal>=1.7,<2"`。
- 两种原始数据转换都需要自备 SegFormer-B5 分割权重。格式、版本和转换方法见[预处理教程](preprocessing.zh-CN.md)。数据和权重请保存在 Git 之外。nuScenes 转换完会记录六相机标定与帧率，直接运行下面的示例，跳过下一节的五路数量检查。

```bash
N=data/processed
S=scene-0655
R=outputs/mini-0655-turbo
python -m instantdrive train --data "$N" --scene "$S" --profile turbo960 --steps 41400 --verify --layers -o "$R"
python -m instantdrive verify "$R"
python -m instantdrive render "$R" --camera 0 1 2 3 4 5 --width 960 --evaluate "$N" --detailed-metrics --no-video -o "$R/metrics"
```

以上命令以 960 × 540 重建一个 2 Hz 六相机场景。显存充足时可改为 `--profile quality --full-resolution`。单独使用 `quality` 会保留 649 步低分辨率预热。不同配置的时间、图像质量与深度误差见[验证报告](validation-v0.3.0.zh-CN.md)。

## 4. 核对已有 Waymo 五路数据

以下目录名可以自行指定。示例场景编号为本地预处理索引。`--data` 指向包含 `000` 和 `066` 的父目录，同时传 `--scene 066`。也可直接传 `--data /datasets/waymo_processed/066` 并省略 `--scene`。不要把 `066/066` 当作默认层级。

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

- 五路相机编号依次为前、左前、右前、左侧和右侧。帧号从 000 连续递增。每个时刻需有 5 张图、相机对应的天空和动态掩码、一个自车姿态和一帧激光点。
- 位姿为 4×4，内参顺序为 `fx fy cx cy k1 k2 p1 p2 k3`。每条激光记录含 14 个 float32，下标 3 至 5 为自车系 XYZ，单位米。旧版支持 `.bin` 或 `.bin.gz`。本项目转换的 `.npy` 仅存三列 XYZ，需保留 `input_validation.json`。
- 优先读取 `fine_dynamic_masks/all`，其次是 `dynamic_masks/all`。同级的 `human` 可选。程序按图像实际尺寸缩放内参并去畸变。若有 `input_validation.json`，实际帧数、图像数和点数需匹配。
- 至少需要一个有可用激光点或人体先验的运动目标。请区分未建模、当前帧无标注和投影到画面外三种情况。
- 仅在指定 `--smpl-model` 时读取人体姿态。仅加载可信的授权模板和姿态文件。不要把数据、权重、人体文件或派生的场景上传到公开仓库。

先做一次轻量检查。以下命令只核对入口与基本计数，训练时会继续校验内容。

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

本次 Waymo 样例分别是 198 个时刻、990 张图和 199 个时刻、995 张图。其他序列按自身帧数判断。

## 5. 训练、验证和评测两个场景

以下为 Linux 单卡命令。先查看 `nvidia-smi`，选择一张空闲卡。`--workers` 调节 CPU 数据读取与投影的并行度。机器 CPU 数量较少时可以降低。使用显存充足的 4090 时，建议先试高容量画质档。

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

复现采用 SMPL 的服务器对照时，在上面每条 `train` 命令中增加 `--smpl-model /path/to/SMPL_NEUTRAL.pkl`，并且每个输入场景的 `humanpose/smpl.pkl` 都必须存在。本次 066 有 6 名行人使用该模板。没有相同姿态或模板时可省略它，模型会对非刚体使用形变场。比较时应同时记录两边的 `tracked_by_model`。

Windows 上的 8 GB 显卡可用下列命令。计算时间紧张时可额外加 `--speed-priority`。保持 `--profile turbo960` 才能使用该开关。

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

### 训练档位与缓存

- 手动选择 `quality` 至少要有 12,000 MiB 空闲，`quality8` 至少 5,700 MiB，`turbo960` 至少 5,100 MiB，`fast960` 至少 4,600 MiB。启动检查无法保证其他程序后来不占显存。
- `turbo960` 依据可用显存、有效目标数和动态高斯数分配容量。空闲显存不足 5,500 MiB 的稀疏场景会减少背景预算。`auto` 可能选择较小宽度或较少更新。严格对比请显式选档。
- `--full-resolution` 关闭所选档位原本的低分辨率预热，不改变档位的目标宽度。`quality` 和 `quality8` 默认有 649 步预热，两个 `turbo960` 档与 `fast960` 全程使用目标尺寸。
- 反复拟合同一场景时可加 `--input-cache /data/private/instantdrive_cache`。不要把缓存放在场景或运行输出内。缓存按数据位置、文件名、大小、修改时间、解码与采样设置等区分，不能替代完整内容校验。原地修改后若保留大小和时间戳，请使用新的缓存目录。只复用可信的本地缓存。`--smpl-model` 和输入缓存不能同时使用。
- `--max-actor-scale 0.65` 在训练中限制动态高斯的单轴标准差，单位米。这个选择会改变画质和编辑外观。建议先在保存副本上试用尺度笔刷。

### 核对 RGB 显存和实际进度

`--profile turbo960 --rgb-storage auto` 在总显存不超过 12 GiB、或放下原始 RGB 后剩余不足 8 GiB 时启用无损打包。其余情况直接保留原始字节。大显存机器可用 `--rgb-storage packed` 强制尝试打包。若某组图像打包后更大，会自动保留原始格式。`raw` 要求有足够显存放下所有原始目标图。这两个手动选项只适用于 `turbo960`。8 GB 设备建议先用默认值。加 `--verify` 时会解码打包数据并逐字节核对。

```sh
python -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf8')); print({k:d[k] for k in ('rgb_storage','packed_frames','checked_rgb_frames','raw_rgb_bytes','target_rgb_bytes','peak_allocated_bytes','updates_verified','finite_faults')})" outputs/mini-0655-turbo/train.json
```

`peak_allocated_bytes` 统计 PyTorch 张量分配，整卡占用另看 `nvidia-smi`。启动空闲显存不足、CUDA 内存分配失败和旧版 contributor 容量异常的处理方法不同。如果日志指向 contributor，请按[修复说明](contributor-overflow.zh-CN.md)升级并重编译，以原来的点数预算重试。

## 6. 验收输出

| 文件 | 核对方法 |
| --- | --- |
| `scene.json` | 时刻、相机内参、有效实例、未观测目标 |
| `settings.json` | 实际 `profile`、学习率、批次、分辨率调度、种子 |
| `train.json` | `training_width=960`、`updates_verified=steps=41400`、`finite_faults=0`。全程原分辨率还应有 `pixel_sampling.warmup_views=0` 和 `distinct_views=all_views` |
| `model.pt` | 推理用检查点，可独立加载。它不含恢复优化器所需的全部状态 |
| `reference.npz`、`verify.json` | 加 `--verify` 后保存参考图，再单独执行 `verify`。Waymo 五路应有 15 张图，nuScenes 六路应有 18 张图，`passed=true`，最坏视图的平均绝对误差低于 0.0001 |
| `layers/` | 下面包含 `static.ply`、`actors/`、`actors.csv`、`layers.json`、`environment.pt` 和单帧 `dynamic.ply` |
| `metrics/render.json`、`metrics/frame_metrics.csv` | 按相机和整场景汇总的分数与逐视角明细 |

计时使用 `training_sec` 对比训练，`wall_sec` 比较运行到保存模型的累计时间，`wall_with_layers_sec` 比较交付可编辑图层所需的累计时间。这些列有重叠，不能相加。`--verify` 在写出检查点后按每路 3 个时刻生成参考图，因此写参考图会增加 `wall_with_layers_sec`，不会增加 `wall_sec`。完整读回、评分、视频和首次编译单独计算。

下面的 Bash 示例假定 `RUN` 指向刚生成的 066 运行目录。

```bash
python -m instantdrive render "$RUN" --camera 0 1 2 3 4 --width 960 -o "$RUN/videos"
python -m instantdrive render "$RUN" --camera 0 --frames 0 144 198 --images --no-video -o "$RUN/stills"
python -m instantdrive render "$RUN" --camera 0 --width 960 --offset 1 -o "$RUN/right_1m"
```

`--offset` 按前相机右轴的米数平移整组相机，负值向左。偏移视角不能与 `--evaluate` 同用。只在未偏移的训练相机上评估原轨迹重建。评分使用量化或编码前的 RGB，视频编码时侧相机可能补一行到偶数高度。

## 7. 常见问题

| 现象 | 检查和处理 |
| --- | --- |
| 旧版不识别 `--layers` 或 `--full-resolution` | 检查 `python -m instantdrive --help`、`python -m pip show instantdrive` 和模块路径。旧 wheel 与源码版本可能并存 |
| 找不到 `nvcc`、`cl.exe` 或宿主编译器 | 先核对当前终端的 PATH、`CUDA_HOME`、Windows 的 `CUDA_PATH` 和 C++ 工具链，再执行 `build --verbose` |
| 扩展编译中断或内存不足 | 先检查是否有其他编译进程。用较小 `MAX_JOBS` 和新的 `INSTANTDRIVE_BUILD_DIR` 重试。不要删除其他任务的构建目录 |
| 刚启动就提示显存不足 | 看空闲显存和同卡任务。指定空闲卡或改用 `turbo960`。修改 `--workers` 只影响 CPU 侧 |
| 找不到文件或相机数不匹配 | 先核对场景根目录、编号、连续帧、五路或六路图像、标定和掩码，再检查 `input_validation.json` |
| `verify` 提示没有参考图 | 训练时需加 `--verify`，并保留同一次生成的 `model.pt` 和 `reference.npz` |
| 服务器提示没有 `DISPLAY` | 用命令行导出和渲染，或把完整图层目录带到有图形界面和 CUDA 的电脑。见[场景编辑教程](editing.zh-CN.md) |
| 输出目录非空 | 传入新的输出路径。检查点、指标、视频和导出图层各自使用独立子目录 |
