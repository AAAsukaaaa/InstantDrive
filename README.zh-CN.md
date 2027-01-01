# InstantDrive v0.4.0

[English](README.md) · [安装 v0.4.0](#安装和验证) · [完整部署教程](docs/deployment.zh-CN.md) · [场景编辑教程](docs/editing.zh-CN.md) · [数据预处理](docs/preprocessing.zh-CN.md) · [人体与推车](docs/smpl-residual.zh-CN.md) · [v0.3.0 版本对照](docs/validation-v0.3.0.zh-CN.md) · [CUDA 修复](docs/contributor-overflow.zh-CN.md) · [历史记录](docs/benchmarks.md) · [实现说明](docs/architecture.md)

InstantDrive 将 Waymo 的五路或 nuScenes 的六路相机图像、激光雷达和目标轨迹重建为可编辑的动态高斯场景。背景、车辆、行人、骑行者、天空、相机位姿和色彩校正在同一个 CUDA 训练过程中优化。训练完成后，只用 `model.pt` 即可渲染，复制完整的 `layers/` 可以继续编辑。所需 C++ 与 CUDA 源码已随项目提供。

**v0.4.0 新增**　可以在预处理前留出部分时间帧，用 CUDA 估计行人姿态，并在骨骼蒙皮后学习局部位移。nuScenes 的推拉物体可独立编辑。[自适应平滑、关节置信度和推车标注监督](docs/smpl-residual.zh-CN.md)仍处于实验阶段，默认关闭。原有训练命令无需增加权重或人工标注。

**兼容性**　保留了 v0.3.0 的五路、六路重建和高密度场景修复。旧版五相机检查点仍可用。8 GB 显卡默认保留 Turbo 的无损 RGB 打包。基于 v0.1.0 的定制项目可单独使用[旧分支兼容补丁](docs/contributor-overflow.zh-CN.md#给-v010-定制分支的补丁)。

## 先选运行方式

| 需求 | 建议配置 | 适用情况 |
| --- | --- | --- |
| 服务器高容量重建 | `--profile quality --full-resolution --layers` | 重点保留静态细节，单卡显存充足 |
| 8 GB 显卡或快速迭代 | `--profile turbo960 --layers` | 根据场景内目标密度安排点数 |
| 优先缩短训练时间 | `--profile turbo960 --speed-priority --layers` | 保留视角和更新次数，减少静态点及高阶球谐更新 |
| 已有旧版模型 | `export-layers 运行目录 -o 新图层目录` | 从检查点拆分，无需重训 |

前三种配置都可从第 1 步开始以 **960 像素宽，41,400 次更新**训练。Waymo 示例数据前三路为 960 × 640，两路侧相机为 960 × 443。`quality` 单独使用时仍保留 649 步半分辨率预热，要求全程 960 时请加 `--full-resolution`。`turbo960` 自带全分辨率设置。`auto` 在 8 GB 显卡上通常会选择 640 宽的 `laptop` 档。

## v0.3.0 实测

下表为单卡 **纯训练秒数 / 原视角 PSNR（dB）**。Waymo 的全部相机均从第一步开始使用 960 像素宽，完整运行 41,400 次更新。服务器为 48 GB 的 RTX 4090，使用可用的 SMPL 先验。每项取 3 个种子的时间中位数和 PSNR 均值。

| Waymo | 4090 Quality | 4090 Turbo | 4090 Speed |
| --- | ---: | ---: | ---: |
| 000 | 31.83 s / 31.61 | 14.11 s / 31.08 | 12.02 s / 30.71 |
| 066 | 37.59 s / 34.49 | 16.27 s / 34.53 | 14.03 s / 34.12 |

下表是 RTX 4060 Laptop 8 GB 的单次实测。使用输入缓存，未加载 SMPL。最后两列分别计至写完图层和完成独立进程重载，均含启动、模型保存和参考图。

| Waymo | 4060 Turbo | 4060 Speed | Turbo 至图层 | Turbo 含校验 |
| --- | ---: | ---: | ---: | ---: |
| 000 | 50.25 s / 31.12 | 40.72 s / 30.72 | 54.97 s | 55.68 s |
| 066 | 47.75 s / 34.71 | 39.01 s / 34.34 | 53.65 s | 54.14 s |

4060 Laptop 共做了 37 次全程 960 像素、41,400 步的新版本测试，含冷缓存、热缓存和无缓存运行。37 次在一分钟内完成训练，24 次在一分钟内写完图层，21 次在一分钟内完成独立校验。整卡采样最高 6,449 MiB，含桌面程序。nuScenes mini 的 Turbo 均值为 37.86 s / 30.42 dB。

nuScenes mini 的 10 个场景在 4090 上均按 960 × 540、41,400 步训练。全宽 Quality 平均 46.79 s / 32.34 dB，Turbo 平均 12.21 s / 30.42 dB。Quality 最慢的是 `scene-0796`，用时 61.48 秒。速度受显卡、场景密度与训练档位影响。

纯训练不含首次编译、原始数据转换、保存、验证和视频导出。原视角分数不能代表横向偏移后的新视角质量。详见[版本对照、误差与复现方法](docs/validation-v0.3.0.zh-CN.md)和[高密度 CUDA 回归](docs/contributor-overflow.zh-CN.md)。运行 `python tools/compare_v030.py` 可从公开 CSV 重新计算。

## 安装和验证

[**下载 v0.4.0 正式版安装包**](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/instantdrive-0.4.0-py3-none-any.whl) · [SHA256SUMS 校验文件](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/SHA256SUMS) · [版本更新说明](https://github.com/AAAsukaaaa/InstantDrive/releases/tag/v0.4.0)

Windows x64 和 Linux x86-64 使用同一个 wheel 安装包，无需克隆仓库。安装包包含 C++ 和 CUDA 源码，安装后请按第 3 步在目标机器编译扩展。

### 1. 准备 Python 和 CUDA 环境

建议使用 Python 3.11、兼容的 NVIDIA 驱动、含 `nvcc` 的 CUDA Toolkit 12.8 和计算能力至少为 8.0 的 NVIDIA 显卡。Linux 参考编译器为 GCC/G++ 12。Windows 需要 Visual Studio 2022 Build Tools 的“使用 C++ 的桌面开发”工作负载、MSVC v143 和 Windows SDK。工具链配置见[部署教程](docs/deployment.zh-CN.md)。

首次安装时，在源码目录之外运行 `python -m venv .venv`。Linux 用 `source .venv/bin/activate` 激活环境，Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1`。如果从 v0.3.0 的 wheel 升级，直接激活原环境即可。

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

### 2. 选择一种安装方式

**在线安装（推荐）**　pip 会从 GitHub 下载正式版安装包，并自动核对 SHA-256。

```sh
python -m pip install --upgrade "https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/instantdrive-0.4.0-py3-none-any.whl#sha256=a1f5c7b81a2a0c956be06b6f1b6ca2967915abb799b72c647204f84933dfeff5"
```

**本地安装**　把 [instantdrive-0.4.0-py3-none-any.whl](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/instantdrive-0.4.0-py3-none-any.whl) 和 [SHA256SUMS](https://github.com/AAAsukaaaa/InstantDrive/releases/download/v0.4.0/SHA256SUMS) 下载到同一目录并进入该目录。Linux 运行 `sha256sum -c SHA256SUMS`。Windows PowerShell 运行 `Get-FileHash -Algorithm SHA256 .\instantdrive-0.4.0-py3-none-any.whl`，将结果中的哈希值与 `SHA256SUMS` 第一列对照。校验一致后执行以下命令。

```sh
python -m pip install --upgrade ./instantdrive-0.4.0-py3-none-any.whl
```

**源码安装**　需要修改代码、运行测试或使用 `tools/` 下的脚本时，建议采用可编辑安装。以下命令使用 v0.4.0 标签。若要在 `main` 分支开发，请跳过 `git switch` 这一行。

```sh
git clone https://github.com/AAAsukaaaa/InstantDrive.git
cd InstantDrive
git switch --detach v0.4.0
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
```

### 3. 编译并验证

首次安装或升级后都需要编译扩展。若使用 wheel，请在源码目录之外执行以下命令，避免 Python 导入其他版本的源码。

```sh
python -m pip check
python -m instantdrive build
python -c "import instantdrive as m; print(m.__version__, m.__file__)"
```

安装 v0.4.0 后，最后一条命令应显示 `0.4.0` 和预期的安装路径。为 RTX 4060 或 4090 预编译时，如果当前环境看不到显卡，可将上面的编译命令替换为 `python -m instantdrive build --arch 8.9`。

- 仅在[转换原始 Waymo TFRecord](docs/preprocessing.zh-CN.md) 时需要额外运行 `python -m pip install "protobuf>=4.25,<7" "google-crc32c>=1.5,<2"`。
- 使用源码安装时，可在仓库根目录执行 `python -m unittest discover -s tests -v`。设置环境变量 `INSTANTDRIVE_TEST_CUDA=1` 后再运行，可增加五路和六路相机的 CUDA 测试。

## 训练与评测

做留出帧评测时，可在 `preprocess` 命令中加 `--holdout-every 5 --holdout-offset 2`。转换器会先筛选训练帧，原始帧号保存在 `split.json` 中。

训练时可用 `--smpl-residual-knots 32` 让 SMPL 顶点在骨骼驱动后学习局部位移。nuScenes 预处理可用 `--include-pushables` 保留推拉物体的独立轨迹。两项默认关闭，详见[人体残差与推拉物体](docs/smpl-residual.zh-CN.md)。

从 Waymo 或 nuScenes 原始数据开始时，可在预处理命令中加 `--hmr2 /path/to/hmr2.ckpt`，用 CUDA 按轨迹估计行人的 24 个关节旋转和体型，生成 `humanpose/smpl.pkl`。在训练命令中加 `--smpl-model /path/to/SMPL_NEUTRAL.pkl` 才会使用这些姿态。两项都可省略，权重和模板需自行提供并遵守对应许可。详见[姿态估计与回退条件](docs/preprocessing.zh-CN.md#行人姿态估计)。

### Linux 服务器

把 `DATA` 改为自己的[五路预处理数据根目录](#使用自己的数据)。每次训练和渲染选择一个新的输出目录。命令使用单张 GPU，编号请按实际空闲卡调整。

```bash
export CUDA_VISIBLE_DEVICES=0
DATA=/datasets/waymo_processed
RUN=outputs/066-quality
python -m instantdrive train --data "$DATA" --scene 066 --profile quality --full-resolution --steps 41400 --layers --verify -o "$RUN"
python -m instantdrive verify "$RUN"
python -m instantdrive render "$RUN" --camera 0 1 2 3 4 --width 960 --evaluate "$DATA" --detailed-metrics --no-video -o "$RUN/metrics"
```

`--verify` 为 Waymo 或 nuScenes 分别保存 15 或 18 个参考视图，独立执行 `verify` 才会重新加载并比较。若有可信、已授权的 SMPL 模板和对应人体姿态，可加 `--smpl-model /path/to/SMPL_NEUTRAL.pkl`。省略该参数时，行人和骑行者使用可学习形变。

### Windows 4060

```powershell
$Data = 'D:\datasets\waymo_processed'
$Run = 'outputs/066-turbo'
python -m instantdrive train --data $Data --scene 066 --profile turbo960 --steps 41400 --layers --verify -o $Run
python -m instantdrive verify $Run
python -m instantdrive render $Run --camera 0 1 2 3 4 --width 960 -o "$Run/videos"
python -m instantdrive edit "$Run/layers" --actor 52 --frame 144 --camera 0
```

训练 `000` 时同时替换场景编号和输出目录，示例车辆改用 54 号、第 190 帧。若反复使用相同数据且未启用 SMPL 和 `--rigid-accessories`，可加 `--input-cache D:\cache\instantdrive`。第一次写入缓存，后续复用预处理结果，每次训练都重新优化。

`train.json` 记录更新次数、像素覆盖、训练时间和启动到模型保存的累计时间。开启图层时另有 `wall_with_layers_sec`。首次编译、单独评测和视频生成均单独计时。详见[性能记录](docs/benchmarks.md)。

### 处理原始数据或使用六相机

[预处理教程](docs/preprocessing.zh-CN.md)包括 Waymo Perception v1 TFRecord、nuScenes v1.0 mini 和可选依赖。转换新数据需要自备 SegFormer-B5 权重。已经完成转换时可跳过第一条命令。

```bash
python -m instantdrive preprocess nuscenes --data /datasets/nuscenes --scene scene-0655 --segformer /models/segformer.b5.1024x1024.city.160k.pth -o data/processed
python -m instantdrive train --data data/processed --scene scene-0655 --profile turbo960 --steps 41400 --layers --verify -o outputs/mini-0655-turbo
python -m instantdrive verify outputs/mini-0655-turbo
python -m instantdrive render outputs/mini-0655-turbo --camera 0 1 2 3 4 5 --width 960 --evaluate data/processed --detailed-metrics --no-video -o outputs/mini-0655-turbo/metrics
```

nuScenes 采用 2 Hz 关键帧，后视相机编号为 5。Waymo 采用 10 Hz，编号为 0 至 4。转换后保留 `input_validation.json`、相机位姿和 `lidar/*.npy`。自带转换器按米输出三列 XYZ。训练时不需要另装 DriveStudio 或 InstantGS。

## 编辑静态与动态层

先看 `layers/actors.csv` 的 ID、有效区间和建议相机。`static.ply` 是世界坐标下的静态高斯，`actors/*.ply` 是各实例的局部高斯，`dynamic.ply` 只包含单个时刻的世界坐标快照。轨迹、形变、骨骼、时变颜色和环境文件应随图层一起保留。

无桌面的 Linux 服务器可直接生成编辑副本。

```bash
L=outputs/066-quality/layers
python -m instantdrive render "$L" --hide 52 --frames 144 --camera 0 --images --no-video -o outputs/066-hide
python -m instantdrive compose "$L" --move 52 0 -0.85 0 --yaw 52 -5 --frame 144 -o outputs/066-moved
python -m instantdrive export-motion "$L" --frames 0 55 144 --only 52 -o outputs/066-track
```

桌面编辑器可调整轨迹、朝向、可见性或局部高斯。**Ctrl+S** 保存完整副本，**Ctrl+Shift+S** 仅保存操作记录，**Ctrl+O** 在原始图层上重放。详见[编辑、导出与遮挡修整](docs/editing.zh-CN.md)。

## 使用自己的数据

使用已获授权的 Waymo 数据，目录遵循 [DriveStudio 的五相机预处理格式](https://github.com/ziyc/drivestudio/blob/main/docs/Waymo.md)。以下是兼容的旧版目录结构。新转换结果的差异见[预处理教程](docs/preprocessing.zh-CN.md)。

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

帧号从 000 开始连续递增，五个相机编号 0 至 4 对应前、左前、右前、左侧和右侧。旧版激光雷达每条记录有 14 个 float32 数值，使用下标 3 至 5 的自车坐标系 XYZ。相机和车辆位姿为 4×4 矩阵。程序从图片读取实际尺寸，按比例调整内参并去畸变。

优先读取 `fine_dynamic_masks/all`，缺失时回退到 `dynamic_masks/all`。对应的 `human` 目录可选。场景至少要有一个能获得可见激光点或人体先验的运动目标。程序直接读取 `.bin` 和 `.bin.gz`，不会修改原数据。

## 训练档位

| 配置 | 训练宽度 | 更新次数 | 静态初始点上限 | 总高斯上限 |
| --- | ---: | ---: | ---: | ---: |
| `quality` | 960 | 41,400 | 900,000 | 3,600,000 |
| `turbo960` | 960 | 41,400 | 597,000 或 948,000 | 1,015,000 或 1,845,000 |
| `turbo960 --speed-priority` | 960 | 41,400 | 542,000 或 866,000 | 845,000 或 1,580,000 |
| `fast960` | 960 | 41,400 | 596,000 或 840,000 | 880,000 或 1,390,000 |
| `quality8` | 960 | 41,400 | 900,000 | 2,000,000 |
| `laptop` | 640 | 16,000 | 300,000 | 1,050,000 |
| `compact` | 480 | 10,000 | 185,000 | 640,000 |

`auto` 在可用显存达到 13 GiB 时选 `quality`，否则依次尝试 `laptop` 和 `compact`。表中的两种点数预算分别对应动态实例密集与稀疏的场景。显存紧张时 `turbo960` 还可能缩小背景预算。

`render --images --no-video` 导出 PNG，`--frames 0 10 20` 选择帧，`--offset 1` 将相机组向右横移 1 米。`--evaluate` 只支持原始相机位姿。`--detailed-metrics` 将分区域 PSNR 和亮度 SSIM 写入 `render.json` 与 `frame_metrics.csv`。原轨迹得分无法替代新视角评价。

## 许可与致谢

本项目基于 [InstantGS](https://github.com/jonggul2/InstantGS) 和 [DriveStudio](https://github.com/ziyc/drivestudio)。源码采用 [Apache-2.0](LICENSE)，保留 [DriveStudio 的 MIT 声明](licenses/DriveStudio.txt)。来源和改动见 [NOTICE](NOTICE)。研究使用时请致谢相应上游工作。Waymo 与 nuScenes 数据、分割权重、人体模板、姿态标注、训练模型和实验媒体均需另行管理，并遵守各自的授权条款。
