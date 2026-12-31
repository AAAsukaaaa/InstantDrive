# InstantDrive

[English](README.md) · [性能与测量口径](docs/benchmarks.md) · [实现说明](docs/architecture.md) · [分层编辑](docs/editing.zh-CN.md)

InstantDrive 用五路相机图像、激光雷达和目标轨迹重建动态驾驶场景。背景、车辆、行人、骑行者、相机位姿、天空和颜色校正共用一个 CUDA 训练过程。训练后可单独加载 `model.pt` 渲染。源码已包含所需的 CUDA 算子，不需要另行安装 InstantGS 或 DriveStudio。

## 安装

建议使用 Python 3.11、PyTorch 2.7.0 的 CUDA 12.8 版、CUDA Toolkit 12.8，以及支持该版本的 NVIDIA 驱动。需要计算能力至少为 8.0 的 NVIDIA 显卡。Windows x64 需要 Visual Studio 2022 Build Tools 的 C++ 工作负载、MSVC v143 和 Windows SDK。Linux 参考环境使用 GCC/G++ 12。请先用 `nvidia-smi` 和 `nvcc --version` 确认驱动和编译器可用。

```powershell
git clone https://github.com/AAAsukaaaa/InstantDrive.git
cd InstantDrive
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m instantdrive build --verbose
python -m unittest discover -s tests -v
```

在 Linux 上将激活命令换成 `source .venv/bin/activate`。如果 Windows 禁止激活脚本，也可直接使用 `.\.venv\Scripts\python.exe`。PyTorch 自带 CUDA 运行库，编译扩展还需要本机的 `nvcc` 和头文件。多版本并存时将 `CUDA_HOME` 指向目标工具包目录，Windows 下让 `CUDA_PATH` 保持一致，并将它的 `bin` 放到当前会话搜索路径首位。

首次构建会编译扩展，之后根据源码、Python、PyTorch 和显卡架构复用已有结果。缓存目录默认是 `~/.cache/instantdrive`，可用 `INSTANTDRIVE_BUILD_DIR` 指定。编译内存不足时将 `MAX_JOBS` 设为 2。更换工具链后可运行 `python -m instantdrive build --rebuild`。

如需在没有数据集的机器上检查 CUDA 全流程，可运行以下测试。它会在临时目录生成包含车辆、行人和骑行者的 8 帧五路样例，覆盖 1,600 步、2,100 步和 5,200 步的短训练测试，检查独立重载、PNG 导出、CUDA 缓冲区与分层编辑。

```powershell
$env:INSTANTDRIVE_TEST_CUDA = '1'
python -m unittest discover -s tests -v
```

## 使用自己的数据

使用已获授权的 Waymo 数据，目录遵循 [DriveStudio 的五相机预处理格式](https://github.com/ziyc/drivestudio/blob/main/docs/Waymo.md)。本仓库从预处理结果开始，原始 TFRecord 转换需要单独完成。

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

帧号从 000 开始连续递增，五个相机编号 0 至 4 对应前、左前、右前、左侧和右侧。激光雷达每条记录有 14 个 float32 数值，使用下标 3 至 5 的自车坐标系 XYZ。相机和车辆位姿为 4×4 矩阵。程序从图片读取实际尺寸，按比例调整内参并去畸变。

优先读取 `fine_dynamic_masks/all`，缺失时回退到 `dynamic_masks/all`。对应的 `human` 目录可选。场景至少要有一个能获得可见激光点或人体先验的运动目标。程序直接读取 `.bin` 和 `.bin.gz`，不会修改原数据。

## 在 8 GB 显卡上重建

```powershell
$Data = 'D:\datasets\waymo_processed'
python -m instantdrive train --data $Data --scene 000 --profile auto --output outputs\000 --verify
python -m instantdrive verify outputs\000
python -m instantdrive render outputs\000 --camera 0 1 2 3 4 --evaluate $Data --output outputs\000\views

python -m instantdrive train --data $Data --scene 066 --profile auto --output outputs\066 --verify
python -m instantdrive verify outputs\066
python -m instantdrive render outputs\066 --camera 0 1 2 3 4 --evaluate $Data --output outputs\066\views
```

把 `$Data` 换成自己的数据根目录，也可以用 `--data D:\datasets\waymo_processed\066` 直接指定单个场景。每轮请使用新的输出文件夹。训练、重载检查和视频导出分别计时。

| 配置 | 训练宽度 | 更新次数 | 静态初始点上限 | 总高斯上限 |
| --- | ---: | ---: | ---: | ---: |
| `quality` | 960 | 41,400 | 900,000 | 3,600,000 |
| `turbo960` | 960 | 41,400 | 597,000 或 948,000 | 1,015,000 或 1,845,000 |
| `turbo960 --speed-priority` | 960 | 41,400 | 542,000 或 866,000 | 845,000 或 1,580,000 |
| `fast960` | 960 | 41,400 | 596,000 或 840,000 | 880,000 或 1,390,000 |
| `quality8` | 960 | 41,400 | 900,000 | 2,000,000 |
| `laptop` | 640 | 16,000 | 300,000 | 1,050,000 |
| `compact` | 480 | 10,000 | 185,000 | 640,000 |

`auto` 按启动时可用显存选择配置。可用 13 GiB 以上优先使用 `quality`，可用 5,000 MiB 以上使用 `laptop`，可用 3,100 MiB 以上使用 `compact`。这是根据约 200 帧场景估算的容量，桌面使用和其他 GPU 任务也会影响实际余量。所有配置均使用完整时间序列和五个相机。想为其他应用多留显存，可指定 `--profile compact`。建议配备 32 GB 系统内存。

### 可编辑的 960 像素重建

`turbo960` 默认优先保留画质。如果更在意等待时间，在 `train` 命令增加 `--speed-priority`。速度档减少静态初始点、收紧投影范围，并降低高阶球谐和部分结构损失的更新频率。两档保持完整五路原生像素、41,400 步、相同运动目标上限和分层导出。背景细节和结构相似度可能下降。

两档在上传时对 RGB 目标做无损压缩，只在显卡上展开当前一批图像。加 `--verify` 会把每张压缩图像与上传原值逐字节比较。模型保存后，独立运行 `verify` 可以检查重新加载前后的 15 张渲染图。启用 `--input-cache` 只复用准备好的输入，训练仍从种子点开始。

在 8 GB 显卡上需要重建和编辑时，选用 `turbo960`。它默认保存可重新组合的高斯层。已有模型也能直接导出分层。桌面编辑器使用 Pillow、Python 的 Tk 组件和 NVIDIA GPU。没有图形桌面时可以用命令行合成和导出。

```powershell
$Data = 'D:\datasets\waymo_processed'
$Run = 'outputs\066_turbo'
python -m instantdrive train --data $Data --scene 066 --profile turbo960 -o $Run --verify
python -m instantdrive verify $Run
python -m instantdrive edit "$Run\layers" --actor 52 --camera 0 --frame 0
python -m instantdrive export-motion "$Run\layers" --frames 0 55 144 --only 52 -o outputs\motion52
```

- 在“合成”视图左击目标编号，调整位置、朝向、可见性，或设置关键帧。右键可以移动、改色或隐藏静态区域。在“所选”视图中右键可单独编辑目标上的高斯。Ctrl+S 保存独立副本。Ctrl+Shift+S 只保存操作记录。用同一份原始图层重新打开编辑器，按 Ctrl+O 恢复记录，也可在 `edit` 命令后加 `--changes <json>`。
- `layers/static.ply` 是静态背景。`layers/actors/` 按真实 ID 保存局部高斯、轨迹和时变参数。`layers/dynamic.ply` 是单帧动态快照。保留 `layers.json` 和 `environment.pt` 用于重新合成与渲染。参见[分层编辑指南](docs/editing.zh-CN.md)。
- 动态目标可能有少量主轴很长的高斯。想在编辑前减少拖影，可以在新训练中加 `--max-actor-scale 0.65`。它将每个动态高斯的主轴标准差限制在 0.65 米内。过小的上限可能造成局部空洞。省略该选项时保留档位默认值。
- `export-motion` 按帧保存世界坐标下的动态高斯序列和 `sequence.json` 索引。去掉 `--only` 导出所有有效实例，去掉 `--frames` 导出整段，可能占用数 GB。支持加载 `--changes` 操作记录。
- 其他档位用 `--layers` 启用分层。只需检查点时用 `--no-layers`。`wall_with_layers_sec` 记录从命令初始化到分层写完的时间。使用 `--verify` 时也包含参考图生成，独立校验和视频导出另计。
- `turbo960` 启动至少需要 5,100 MiB 可用显存。轨迹不超过 8 条且目标高斯少于 32,000 时采用静态场景的训练安排。此时若可用显存低于 5,500 MiB，会调低背景点数预算。所有 41,400 次更新保持原生 960 像素训练宽度，训练步数不按时间截断。它调整了高阶球谐和结构损失的更新频率，局部质量与 `quality8` 或服务器配置可能有差异。
- 对压缩的激光雷达文件，可额外安装 `python -m pip install --no-build-isolation -e ".[gzip]"` 加速解压，未安装时使用 Python 的 gzip。

### 其他 960 像素配置

在 4060 笔记本上需要五路原生 960 像素、41,400 步和可编辑高斯层时，建议 `--profile turbo960`。000 和 066 最近 8 次实测训练用时 40.57–52.93 秒。复用输入缓存时，画质档分别在 59.90、59.33 秒写完图层。加 `--speed-priority` 后分别为 48.75、46.99 秒。无缓存时两档均可能超过一分钟。首次编译、独立重载校验和视频另计。详见[两档速度、显存及画质实测](docs/benchmarks.md#editable-960-pixel-scenes)。

在 RTX 4060 Laptop 8 GB 实测中，关闭输入缓存的 `fast960` 在 000 和 066 上从启动到保存分别用时 57.82 秒和 57.62 秒，整卡显存峰值为 5,618 MiB 和 4,740 MiB。两场景的原视角整图 PSNR 比服务器低 1.07 和 0.93 dB。高画质档将差距缩小到 0.27 和 0.19 dB。详见[统一 960 像素评估结果](docs/benchmarks.md#960-pixels-on-the-rtx-4060-laptop-gpu)。

需要复用原快速配置时显式指定 `fast960`。41,400 次更新全部使用 960 像素宽的整图，覆盖完整时序和五路相机。Waymo 前三路尺寸为 960 × 640，左右侧相机为 960 × 443。以下命令保留原来的数据目录，并将新结果写入独立文件夹。

```powershell
$Data = 'D:\datasets\waymo_processed'
python -m instantdrive train --data $Data --scene 066 --profile fast960 --output outputs\066_960 --verify
python -m instantdrive verify outputs\066_960
python -m instantdrive render outputs\066_960 --camera 0 1 2 3 4 --evaluate $Data --output outputs\066_960\views
```

训练前根据可用显存和动态目标分配点数。运动轨迹不超过 8 条、目标高斯点少于 32,000 且显存可用量达到 5,300 MiB 时，使用 `open` 参数为背景多分配点数。其他情况使用 `busy` 参数，为动态目标预留计算时间。可在 `settings.json` 查看实际配置。

如果优先考虑细节，可指定 `quality8`。它保留原服务器前 649 步半分辨率预热和较长的双视角训练阶段，点数上限为 200 万。显存占用及用时会增加。`fast960` 启动时至少需要 4,600 MiB 可用显存，`quality8` 至少需要 5,700 MiB。更长、更密集的场景可能需要更大余量。

多次训练同一场景时可在训练命令后添加 `--input-cache D:\cache\instantdrive`。首次会生成本机输入缓存，后续复用解码、标定、压缩掩码、深度射线、激光投影和目标输入。相同种子、体素尺寸和预算还可复用初始点集，每次重新初始化并训练完整模型。每个场景和输入配置需多留数 GB 磁盘空间。缓存默认关闭，不能与 `--smpl-model` 联用。数据文件名、大小和修改时间都没变但内容发生变化时，请改用其他缓存目录。缓存含原始数据派生内容，请保留在本机。

计时前先运行一次 `python -m instantdrive build`。查看 `train.json` 中的 `updates_verified`、`pixel_sampling` 和 `input_cache` 确认更新次数、整图覆盖与缓存状态。`training_sec` 记录训练段，`wall_sec` 从命令初始化计到保存完成。重载校验和视频导出另计。60 秒是针对测试场景的目标，显卡功耗、桌面负载与场景复杂度都会影响实测时间。

在 RTX 4060 Laptop 8 GB 实测中，默认 `laptop` 档从启动到保存用时 27.12 秒和 34.77 秒。快速预览可用 `--profile laptop --steps 8000`，两段用时 19.17 秒和 24.53 秒。`compact` 档用时 14.47 秒和 18.52 秒，整卡显存峰值低于 3,500 MiB。时间不含首次编译、保存后的校验和视频导出。详见[同尺寸画质与速度对照](docs/benchmarks.md#faster-previews-on-the-rtx-4060-laptop-gpu)。

- `--workers` 调整 CPU 解码并发数。`--steps` 可覆盖步数，下限 1,600。`--decode pil` 可改用 Pillow 缩放 RGB 图像。`--seed` 设置采样种子，GPU 并行计算仍可能产生细小差异。
- 默认行人和骑行者使用可学习的时变形变。有合法授权的中性人体模板以及对应的 `humanpose/smpl.pkl` 时，可附加 `--smpl-model /secure/SMPL_NEUTRAL.pkl` 启用 24 关节模型。只有显式指定模板才会读取人体 pickle 文件。请仅使用可信来源的文件。
- `--verify` 在保存后渲染首、中、尾三帧的五路图像。`verify` 用新进程加载检查点并对照这 15 个视图。`train.json` 记录实际更新数、覆盖率、耗时和显存，`scene.json` 记录参与和未参与建模的目标，`settings.json` 记录配置。`model.pt` 用于渲染，不含续训所需的优化器状态。

## 查看结果

视频按相机编号保存为 `cam_0.mp4` 到 `cam_4.mp4`，默认每秒 10 帧。编码时会为奇数高度补一行。`render.json` 记录补行前尺寸以及可选的原视角指标。

```powershell
python -m instantdrive render outputs\066 --camera 0 --frames 0 99 198 --images --no-video --output outputs\066\frames
python -m instantdrive render outputs\066 --camera 0 --width 960 --offset 1 --output outputs\066\right
```

要逐帧比较画质，先给 `--evaluate` 指定预处理后的数据根目录。以下命令把每张图的结果保存为 `frame_metrics.csv`，按相机和整个场景汇总到 `render.json`。

```powershell
python -m instantdrive render $Run --width 960 --camera 0 1 2 3 4 --evaluate $Data --detailed-metrics --no-video -o outputs\eval066
```

PSNR 在整图、静态背景、标注的动态区域和行人区域分别累计 RGB 误差后换算。亮度 SSIM 使用有效的 11×11 窗口。没有对应标注时相应区域的指标留空。编辑前可在 `layers/actors.csv` 中查找目标 ID、帧区间与建议相机，操作方法见[分层编辑说明](docs/editing.zh-CN.md)。

`--offset` 以米为单位沿前相机右轴横移整个相机组，正值向右。原视角 PSNR 不能验证横移视角质量，因此启用横移时禁止同时传入 `--evaluate`。只想测指标时使用 `--evaluate 数据根目录 --no-video`。

## 许可与致谢

本项目基于 [InstantGS](https://github.com/jonggul2/InstantGS) 和 [DriveStudio](https://github.com/ziyc/drivestudio)。源码采用 [Apache-2.0](LICENSE)，保留 [DriveStudio 的 MIT 声明](licenses/DriveStudio.txt)。来源和改动见 [NOTICE](NOTICE)。研究使用时请致谢相应上游工作。Waymo 数据、人体模板、姿态标注、训练模型和实验媒体均需另行管理，并遵守各自的授权条款。
