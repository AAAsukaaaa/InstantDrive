# 人体残差与推拉物体

[项目主页](../README.zh-CN.md) · [English](smpl-residual.md) · [原始数据转换](preprocessing.zh-CN.md) · [场景编辑](editing.zh-CN.md)

人体局部运动和独立推车约束默认关闭。可以在同一份已含人体姿态的预处理数据上切换三种人体训练方式。

| 训练参数 | 有效人体的运动模型 |
| --- | --- |
| 不指定 SMPL 模板 | 原有自由形变 |
| `--smpl-model "$SMPL"` | 原有 SMPL 骨骼蒙皮 |
| `--smpl-model "$SMPL" --smpl-residual-knots 32` | SMPL 骨骼蒙皮后加可学习的顶点位移 |

```bash
# 指定已解包的 mini 根目录、有权使用的权重、SMPL 模板和新的输出位置。
python -m instantdrive preprocess nuscenes --data "$MINI" --scene scene-0553 \
  --version v1.0-mini --segformer "$SEGFORMER" --hmr2 "$HMR2" --pose-batch 32 \
  --include-pushables --workers 12 -o "$PROCESSED"

python -m instantdrive train --data "$PROCESSED" --scene scene-0553 \
  --profile quality --steps 41400 --workers 32 --decode fast --seed 0 \
  --smpl-model "$SMPL" --smpl-residual-knots 32 --verify -o "$RUN"
python -m instantdrive verify "$RUN/model.pt"
```

Waymo 使用相同的训练参数，换成已[提取姿态](preprocessing.zh-CN.md#行人姿态估计)的 Waymo 数据和场景编号。新旧方法比较时请固定输入、帧范围、分辨率和随机种子，并为每次重建使用独立的输出目录。首次编译 CUDA 扩展会额外耗时。

## 位移参数

每个人仍使用 6,890 个顶点和 24 个关节。先用原姿态做线性混合蒙皮，再在行人局部坐标系加上逐顶点 XYZ 位移，最后乘以行人轨迹变换。时间上对相邻两个等间距节点做线性插值。位移从零开始，CUDA 更新合并同一批次中落在同一节点的梯度，用 Adam 优化，并把每个向量限制在半径 0.18 米的球内。该分支不增加高斯数量。

节点数可取 2 到 128，最多使用场景帧数，0 关闭。没有可用人体时不分配残差。32 个节点的训练缓冲约为每人 10.09 MiB，存盘位移约为每人 2.52 MiB。节点越密，拟合特定时刻的自由度越高。原相机上的分数提升还需用留出帧或新视角验证泛化。

`train.json` 的 `smpl_residual` 记录时间节点数、实际更新的顶点和时间节点组合数，以及位移模长的均值和最大值。包含残差的模型使用 `instantdrive-smpl-residual-1` 文件格式。加载、分层导出和合成请使用支持此版本的代码。旧模型继续使用 `instantdrive-1`。

## 自适应时间节点与关节置信度

基础训练无需姿态文件。要启用下面的选项，请先取得可信且有权使用的 HMR2 ViT-H 权重和中性 SMPL 模板。示例中的 `MINI` 指向解包后的数据集，`SEGFORMER`、`HMR2`、`SMPL` 分别指向分割权重、姿态权重和模板。每种输入划分使用独立的 `PROCESSED`，每次训练使用新的 `RUN`。这条命令无需推车人工标注。

```bash
python -m instantdrive preprocess nuscenes --data "$MINI" --scene scene-0553 \
  --version v1.0-mini --segformer "$SEGFORMER" --hmr2 "$HMR2" --pose-batch 32 \
  --holdout-every 5 --holdout-offset 2 --include-pushables -o "$PROCESSED"

python -m instantdrive train --data "$PROCESSED" --scene scene-0553 \
  --profile quality --steps 41400 --seed 0 --workers 32 --decode fast \
  --smpl-model "$SMPL" --smpl-residual-knots 32 --smpl-adaptive \
  --joint-confidence --rigid-accessories --layers --verify -o "$RUN"
python -m instantdrive verify "$RUN/model.pt"
```

- `--holdout-every 5 --holdout-offset 2` 在轨迹编号、分割、点云初始化和姿态估计前留出原始编号为 2、7、12 等的内部帧，始终保留首尾帧。`split.json` 记录映射。去掉这两个参数即可使用全部帧。对输出目录运行 `render --evaluate` 评估的是训练视角，不能当作留出帧分数。
- `--smpl-adaptive` 按帧数、帧率和每条轨迹的有效范围调整时间节点。32 是上限。CUDA 中一阶和二阶差分的权重分别由 `--residual-velocity` 和 `--residual-acceleration` 设置，默认 0.0015、0.0005，允许范围分别为 0 到 0.05、0 到 0.02。
- `--joint-confidence` 依赖自适应模式。训练读取同一份输入的 `humanpose/observations.json` 和 `input_validation.json`，以可见度、人体像素支持、连续实测姿态间的关节运动和蒙皮权重调整平滑强度。插补的姿态不参与运动量估计。观测重复、有效帧不匹配或时间戳非递增时会报错。
- 训练结束后检查 `train.json` 中的 `smpl_residual`、`plan` 和 `joint_gain`。默认 `quality` 的前 649 步采用低分辨率预热，全程 960 时另加 `--full-resolution`。使用 SMPL 或 `--rigid-accessories` 时不要同时加 `--input-cache`。

置信度是一种可见度估计。一次单种子对照中，启用关节加权后，18 个可评估行人场景的训练与留出帧行人 PSNR 差距都扩大了。建议保留基线，单独核对留出帧，不将训练分数当作新视角画质。

## nuScenes 推拉物体

预处理时加 `--include-pushables`，可保留推拉物体、婴儿车和行李等有标注的独立轨迹。它们在训练时使用刚体模型。通常要求平面累计移动超过 0.5 米。另加 `--rigid-accessories` 可保留暂时停放的物体，并在局部短激光边上插值补点。仍需至少两个时刻的标注和可用的激光点。到这一步都不需要手工标点。

## 可选的推车标注监督

这项实验支持每个六相机场景中的一辆小型刚性推车。`LABELS` 指向与当前场景和帧划分完全匹配的本地 JSON，`CART_RUN` 指向新目录。省略 `--cart-labels` 时，程序查找预处理场景目录下的 `cart_labels.json`。可以独立使用推车约束，也可叠加上节的人体参数。

```bash
python -m instantdrive train --data "$PROCESSED" --scene scene-0553 \
  --profile turbo960 --steps 41400 --rigid-accessories \
  --cart-supervision both --cart-labels "$LABELS" --layers --verify -o "$CART_RUN"
python -m instantdrive verify "$CART_RUN/model.pt"
```

- `geometry` 在物体局部坐标系中三角化关键点，用 369 个几何锚点替换插值点，保留原始激光点。尽量选取观察方向有差异的帧。该先验假定目标符合指定的推车形状，任一局部坐标轴上绝对值超过 0.8 米的锚点会被拒绝。
- `silhouette` 约束投影不透明度与轮廓的重合度。插值点不足时可以单独使用。`both` 同时启用两者。查看 `train.json` 中的 `cart_supervision` 可核对目标编号、观测帧号、实际更新次数和相应诊断值。细杆、车轮和遮挡面仍可能重建不完整。

### 标注 JSON

下面是虚构的格式示例。真实数据需自行标注。`scene` 是预处理后的场景名，`track_id` 是该场景内的 Pushable 整数编号。`train_indices` 必须等于 `split.json` 中完整的 `train`，未划分时填从 0 开始的全部帧号。至少标注两个不同的训练时刻，每个时刻只选一路 0 至 5 号相机。`frame` 是 `train_indices` 内的下标，例中的 2 对应原始帧 3。

```json
{
  "format": "instantdrive-cart-1",
  "scene": "scene-0001",
  "track_id": 9,
  "train_indices": [0, 1, 3, 4],
  "observations": [
    {"frame": 0, "camera": 0, "points": [[60,45],[88,47],[67,67],[111,71],[71,114],[106,119],[70,130],[95,132],[126,130],[67,68],[108,71],[105,109],[72,107]]},
    {"frame": 2, "camera": 1, "points": [[58,45],[85,48],[66,65],[111,72],[70,112],[108,117],[70,130],[96,134],[128,128],[65,66],[110,72],[108,108],[71,105]]}
  ]
}
```

在相机原图上，用曝光时刻位姿和相机内参投影推车原点。将投影坐标向零取整，再各减去 100，得到 200 × 200 裁剪框的左上角。相对左上角标注 13 对 [x, y]，各坐标均应在 [0, 200) 内。依次是两个把手端点、两个上沿端点、两个下角、两个大轮中心、一个小轮中心、载物区域按周界排列的四角。不同帧保持相同物理点顺序。不要使用训练缩放后的图片。标注、数据、模板和导出的模型请保存在私有目录。

## 单独检查推车

根据 `layers/actors.csv` 和观测文件选取对应的推车编号 `ID`、训练帧号 `FRAME` 和相机号 `CAM`。

```bash
python -m instantdrive render "$CART_RUN/layers" --only "$ID" --frames "$FRAME" \
  --camera "$CAM" --images --no-video -o "$CART_RUN/isolated"
python -m instantdrive render "$CART_RUN/layers" --move "$ID" 0 0.5 0 --frames "$FRAME" \
  --camera "$CAM" --images --no-video -o "$CART_RUN/moved"
```

第一条只显示推车，第二条沿场景 Y 轴平移 0.5 米，保留行人与背景的原坐标。也可以在新的输出目录中用 `--hide "$ID"` 检查移走目标后露出的背景。未被其他视角拍到的区域仍可能存在空洞。
