# InstantDrive

[English](README.md) · [完整部署教程](docs/deployment.zh-CN.md) · [场景编辑教程](docs/editing.zh-CN.md) · [4090 复测](docs/benchmark-4090.zh-CN.md) · [历史记录](docs/benchmarks.md) · [实现说明](docs/architecture.md)

InstantDrive 将五路相机图像、激光雷达和目标轨迹重建为可编辑的动态高斯场景。背景、车辆、行人、骑行者、天空、相机位姿和色彩校正在同一个 CUDA 训练过程中优化。训练完成后，只用 `model.pt` 即可渲染，复制完整的 `layers/` 可以继续编辑。所需 C++ 与 CUDA 源码已随项目提供。

## 先选运行方式

| 需求 | 建议配置 | 适用情况 |
| --- | --- | --- |
| 服务器高容量重建 | `--profile quality --full-resolution --layers` | 重点保留静态细节，单卡显存充足 |
| 8 GB 显卡或快速迭代 | `--profile turbo960 --layers` | 根据场景内目标密度安排点数 |
| 优先缩短训练时间 | `--profile turbo960 --speed-priority --layers` | 保留视角和更新次数，减少静态点及高阶球谐更新 |
| 已有旧版模型 | `export-layers 运行目录 -o 新图层目录` | 从检查点拆分，无需重训 |

前三种配置都可从第 1 步开始以 **960 像素宽，41,400 次更新**训练。示例数据前三路为 960 × 640，两路侧相机为 960 × 443。`quality` 单独使用时仍保留 649 步半分辨率预热，要求全程 960 时请加 `--full-resolution`。`turbo960` 自带全分辨率设置。`auto` 在 8 GB 显卡上通常会选择 640 宽的 `laptop` 档。

## 单卡 RTX 4090 复测

每格为**纯训练时间中位数 / 原视角全图 PSNR 均值（dB）**。五相机全时序，每个配置用三个种子，从第一步开始使用 960 像素宽，均完成 41,400 次更新。旧版全宽使用原始 v0.1.0 加上关闭半分辨率预热的补丁。

| 场景 | 旧版全宽 | Quality | Turbo | Speed |
| --- | ---: | ---: | ---: | ---: |
| 000 | 34.05 s / 31.61 | 31.86 s / 31.58 | 14.43 s / 31.14 | 12.26 s / 30.71 |
| 066 | 37.30 s / 34.41 | 37.72 s / 34.48 | 16.70 s / 34.60 | 14.39 s / 33.85 |

Quality 与旧版全宽的训练预算匹配。计入可编辑图层和验证参考图，Quality 的累计用时为 38.20 和 47.64 秒。066 的纯训练用时略有增加。Turbo 调整采样和点数预算，在 066 的动态区域提高 1.86 dB，静态区域下降 0.36 dB。000 和 066 的结论不同。详细结果见[实测报告与复现命令](docs/benchmark-4090.zh-CN.md)，包含静态、动态和行人 PSNR、SSIM-Y、LPIPS、五路分相机结果及默认预热对照。

使用 `python tools/compare_4090.py` 可从仓库内的[逐次记录](docs/benchmarks/rtx4090/runs.csv)重新计算主表，不需要 GPU 或数据集。

## 安装和验证

建议使用 Python 3.11、PyTorch 2.7.0 的 CUDA 12.8 版、CUDA Toolkit 12.8 和计算能力至少 8.0 的 NVIDIA 显卡。Linux 参考编译器为 GCC/G++ 12。Windows 需要 Visual Studio 2022 Build Tools 的 C++ 工作负载、MSVC v143 和 Windows SDK。先检查 `nvidia-smi` 与 `nvcc --version`。更多环境检查及故障处理见[部署教程](docs/deployment.zh-CN.md)。

```sh
git clone https://github.com/AAAsukaaaa/InstantDrive.git
cd InstantDrive
python -m venv .venv
```

Linux 用 `source .venv/bin/activate` 激活，PowerShell 用 `.\.venv\Scripts\Activate.ps1`。激活后执行下列命令。

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m instantdrive build
python -m unittest discover -s tests -v
```

首次运行会编译本地扩展。显卡被其他训练占用时，若已安装宿主编译器、CUDA Toolkit 和 CUDA 版 PyTorch，可用 `python -m instantdrive build --arch 8.9` 为 4090 或 4060 提前编译。设置环境变量 `INSTANTDRIVE_TEST_CUDA=1` 后重新运行测试会增加 CUDA 检查，测试会自行生成小场景。

## 训练与评测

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

`--verify` 保存 15 个参考视图，独立执行 `verify` 才会重新加载并比较。若有可信、已授权的 SMPL 模板和对应人体姿态，可加 `--smpl-model /path/to/SMPL_NEUTRAL.pkl`。省略该参数时，行人和骑行者使用可学习形变。

### Windows 4060

```powershell
$Data = 'D:\datasets\waymo_processed'
$Run = 'outputs/066-turbo'
python -m instantdrive train --data $Data --scene 066 --profile turbo960 --steps 41400 --layers --verify -o $Run
python -m instantdrive verify $Run
python -m instantdrive render $Run --camera 0 1 2 3 4 --width 960 -o "$Run/videos"
python -m instantdrive edit "$Run/layers" --actor 52 --frame 144 --camera 0
```

训练 `000` 时同时替换场景编号和输出目录，示例车辆改用 54 号、第 190 帧。若反复使用相同数据且未启用 SMPL，可加 `--input-cache D:\cache\instantdrive`。第一次写入缓存，后续复用预处理结果，每次训练都重新优化。

`train.json` 记录更新次数、像素覆盖、训练时间和启动到模型保存的累计时间。开启图层时另有 `wall_with_layers_sec`。首次编译、单独评测和视频生成均单独计时。详见[性能记录](docs/benchmarks.md)。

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

本项目基于 [InstantGS](https://github.com/jonggul2/InstantGS) 和 [DriveStudio](https://github.com/ziyc/drivestudio)。源码采用 [Apache-2.0](LICENSE)，保留 [DriveStudio 的 MIT 声明](licenses/DriveStudio.txt)。来源和改动见 [NOTICE](NOTICE)。研究使用时请致谢相应上游工作。Waymo 数据、人体模板、姿态标注、训练模型和实验媒体均需另行管理，并遵守各自的授权条款。
