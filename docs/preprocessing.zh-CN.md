# 从原始数据准备 InstantDrive 场景

[项目主页](../README.zh-CN.md) · [部署环境](deployment.zh-CN.md) · [编辑图层](editing.zh-CN.md) · [English](preprocessing.md)

已有 DriveStudio 五路预处理场景时，可直接运行 `train`。确认 `--data` 指向场景的父目录，场景内直接包含 `images/`、`lidar/`、`ego_pose/` 等文件夹。如果目录是 `processed/066/images/`，使用 `--data processed --scene 066`，不要重复嵌套场景号。

从原始数据开始时，先按部署教程安装 CUDA 版 PyTorch 与项目。转换器独立运行，无需 DriveStudio、TensorFlow、nuScenes devkit 或已编译的训练扩展。两种原始数据都需要自行准备获授权的 Cityscapes 19 类 SegFormer-B5 权重，采用原 MMSeg 的键名，例如 `segformer.b5.1024x1024.city.160k.pth`。项目不附带数据或权重。

## Waymo Perception v1

每次输入一段 TFRecord。`--scene` 由调用者指定，只用于给输出目录命名。要复现已有工程的数字编号，请按该工程使用的清单匹配源文件，并核对输出清单中的上下文名称。不同清单的同一编号可能指向不同片段。

```bash
python -m pip install "protobuf>=4.25,<7" "google-crc32c>=1.5,<2"
export CUDA_VISIBLE_DEVICES=0
WEIGHTS=/models/segformer.b5.1024x1024.city.160k.pth
python -m instantdrive preprocess waymo --data /datasets/segment.tfrecord \
  --scene 295 --segformer "$WEIGHTS" --output data/processed
```

Windows PowerShell 也支持相同的命令行参数。示例中的路径需要换成本机路径，显存较小时先把分割批量调到 2。

```powershell
$Weights = 'D:\models\segformer.b5.1024x1024.city.160k.pth'
python -m pip install "protobuf>=4.25,<7" "google-crc32c>=1.5,<2"
python -m instantdrive preprocess waymo --data D:\datasets\segment.tfrecord --scene 295 --segformer $Weights --batch 2 --output data\processed
```

输入需包含五路相机、五台激光雷达的首回波、顶部雷达逐点采集位姿和目标轨迹。读取器校验 TFRecord 的 CRC 与片段上下文。CUDA 将距离图转换为自车坐标系下的 XYZ，并对顶部雷达做运动补偿。这里使用 v1 TFRecord，未提供 v2 Parquet 转换器。

## nuScenes v1.0

原始根目录应直接包含 `samples/` 与 `v1.0-mini/` 或 `v1.0-trainval/`。需要六路关键帧图像、`LIDAR_TOP` 点云和对应的元数据 JSON。加载器不使用中间 sweeps、雷达或未标注的测试集。验证覆盖 mini 的 10 个场景，trainval 有读取入口，未做全量实测。

```bash
export CUDA_VISIBLE_DEVICES=0
WEIGHTS=/models/segformer.b5.1024x1024.city.160k.pth
python -m instantdrive preprocess nuscenes --data /datasets/nuscenes \
  --version v1.0-mini --scene scene-0655 --segformer "$WEIGHTS" -o data/processed
```

批量处理时，请选用新的输出根目录，每个序列会生成一个子目录。批量命令只装载一次分割权重并建立一次索引。若只需要一个场景，执行上面的单场景命令即可。

```bash
python -m instantdrive preprocess nuscenes --data /datasets/nuscenes \
  --version v1.0-mini --scene all --segformer "$WEIGHTS" -o data/mini_all
```

```powershell
$Weights = 'D:\models\segformer.b5.1024x1024.city.160k.pth'
python -m instantdrive preprocess nuscenes --data D:\datasets\nuscenes --scene scene-0655 --segformer $Weights --batch 2 -o data\processed
```

| 相机编号 | Waymo | nuScenes |
| ---: | --- | --- |
| 0 | 前 | 前 |
| 1 | 左前 | 左前 |
| 2 | 右前 | 右前 |
| 3 | 左侧 | 左后 |
| 4 | 右侧 | 右后 |
| 5 | 无 | 正后 |

nuScenes 的激光点先转换到该次雷达采集时刻的自车坐标系。`camera_poses.npy` 保留每路相机实际曝光时刻的 OpenCV 相机到全局的矩阵。训练以首帧雷达时刻的自车坐标系为原点，保留后视范围内的点。标注轨迹按 2 Hz 关键帧使用。不要删除相机位姿文件或把第六路当成冗余数据。

## 输出与核对

转换器先写入临时目录，完成后再将其改名为目标场景。目标场景已存在时会停止，避免混合新旧掩码。像素尺寸、相机编号和帧号需与标定匹配。

```text
data/processed/scene-0655/
  input_validation.json
  ego_pose/000.txt
  extrinsics/0.txt
  intrinsics/0.txt
  camera_poses.npy
  images/000_0.jpg
  lidar/000.npy
  sky_masks/000_0.png
  fine_dynamic_masks/all/000_0.png
  fine_dynamic_masks/human/000_0.png
  instances/instances_info.json
```

- `input_validation.json` 记录数据集、帧率、相机、图像与激光点计数、时间戳及输入格式。请保持它与数据一起移动。
- 原始 JPEG 直接复制。输出激光点为 `float32[N,3]`，单位为米。旧五路数据中每点 14 个数的 `.bin`、`.bin.gz` 仍可读取。两种布局分别由元数据识别，不可直接改后缀混用。
- 目标框投影与语义分割共同生成掩码。Waymo 使用速度超过 1 m/s 的条件筛选动态掩码。nuScenes 使用加载器的累计运动阈值。分割采用单尺度推理，结果可能与旧滑窗流程有差别。
- 不指定 `--hmr2` 时，转换器跳过人体姿态估计。行人和骑行者默认使用可学习形变。场景至少要有一个具备相机可见激光点或可用人体先验的动态目标。

```bash
python -c "import json,pathlib; d=pathlib.Path('data/processed/scene-0655'); m=json.loads((d/'input_validation.json').read_text(encoding='utf8')); print(m['frames'],m['images'],m['fps']); assert len(list((d/'images').glob('*.jpg')))==m['frames']*len(m['cameras'])==m['images']; assert len(list((d/'lidar').glob('*.npy')))==m['frames']"
python -m instantdrive train --data data/processed --scene scene-0655 --profile turbo960 --steps 41400 --layers --verify -o outputs/mini-0655
python -m instantdrive verify outputs/mini-0655
python -m instantdrive render outputs/mini-0655 --camera 0 1 2 3 4 5 --width 960 --evaluate data/processed --detailed-metrics --no-video -o outputs/mini-0655/metrics
```

## 行人姿态估计

使用已获得授权的 4DHumans HMR2 ViT-H 权重和中性 SMPL 模板。预处理使用前者，训练使用后者，二者都需自行准备。只读取可信来源的模型和姿态文件。以下示例在 Bash 中运行，先将环境变量设为对应文件或目录的路径。

```bash
python -m instantdrive preprocess waymo --data "$RECORD" --scene 100 --segformer "$SEGFORMER" --hmr2 "$HMR2" --pose-batch 32 -o data/body
python -m instantdrive preprocess nuscenes --data "$MINI" --scene all --version v1.0-mini --segformer "$SEGFORMER" --hmr2 "$HMR2" -o data/body
python -m instantdrive train --data data/body --scene 100 --profile quality --smpl-model "$SMPL_NEUTRAL" -o outputs/100-smpl
python -m instantdrive train --data data/body --scene 100 --profile quality -o outputs/100-deform
```

1. 对每条移动行人轨迹，用标定参数和拍摄位姿投影三维框，再用同一次分割中的人像像素筛选。要求原图可见框高至少 40 像素，至少 65% 的投影框在画面内，框内人像占比至少 8%，中心区域存在人像像素。每人每帧最多选择一路相机。多人重叠或严重遮挡时，姿态和身份仍可能有误。
2. CPU 负责解码和轨迹关联。CUDA 完成图像裁剪、半精度 ViT-H 编码、单精度人体参数回归及旋转转换。`--pose-batch` 默认 32 人，可按显存调整。批量处理多个场景只加载一次网络。
3. `humanpose/smpl.pkl` 保存相机坐标下的根朝向、23 个关节的局部旋转、逐轨迹体型中位数、相机编号和有效帧。训练时转换到场景坐标，缺帧在物体局部坐标中借用邻近姿态。至少两帧有效且有效位置累计移动超过 0.5 米，训练才会采用 SMPL。其余有激光点支持的行人沿用可形变模型。开启 SMPL 时请勿启用训练输入缓存。
4. `input_validation.json` 统计测量数，训练输出的 `scene.json` 记录实际采用的 `SMPLNodes`。`humanpose/observations.json` 与 `humanpose/pedestrians/` 供核查和评测使用。后者在姿态筛选前生成，采用分割分辨率，空掩码省略。行人掩码只用于评测。启用 `--joint-confidence` 时，训练还会读取选中的观测及激光雷达时间戳。

## 留出帧与附加轨迹

默认保留全部帧。任一种原始数据转换命令都可加 `--holdout-every 5 --holdout-offset 2`。间隔 N 至少为 2，偏移 K 默认为 `N // 2`，取值 0 到 N−1。保留序列首尾帧，留出中间原始帧号除以 N 余 K 的帧。时间戳必须严格递增，留出集不能为空。

转换器先划分帧，再进行轨迹编号、姿态关联、分割和点云初始化。`split.json` 保存场景、原始总帧数、训练与留出帧号 `train`、`test`，以及原始微秒时间戳 `all_us`。输出目录只写训练帧，文件按训练序号从 0 排列。留出帧评测需要另外保留原始数据。对该目录执行 `render --evaluate` 得到的是训练视角分数。恒定帧率播放会压缩跨过留出帧的时间间隔。

nuScenes 可加 `--include-pushables` 单独保留推拉物体、婴儿车和行李，不适用于 Waymo。可选的[推车标注](smpl-residual.zh-CN.md)须与当前输出场景、轨迹和帧划分匹配。

## 占用和计时

`--batch` 控制分割推理的最大图像批量，默认 12。显存不足先尝试 2 或 1。`--workers` 控制 CPU 并发，默认 12。`--mask-width` 允许 128 至 2048 之间的 32 的倍数，默认 Waymo 为 1280，nuScenes 为 960。减小宽度可能损失小目标轮廓。分割掩码最终会恢复到原图尺寸。分割分辨率和训练分辨率分开配置。

统计原始数据到模型的总工时时，请分别记录解压、转换、构建、训练和独立评测。场景内部计时包含掩码、可选的姿态写入和 CUDA 同步，截止于最终清单序列化与目录改名之前。首场景的启动时间含加载权重和建立索引。相机筛选计入图像阶段，`pose_inference_and_save_sec` 只统计选中图像的重读、裁剪、估计和保存。Linux 可在命令前加 `time` 统计完整进程耗时。
