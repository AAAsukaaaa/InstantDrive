# 人体残差与推拉物体

两个开关分别控制人体局部运动和独立物体轨迹，默认都关闭。可以在同一份已含人体姿态的预处理数据上切换三种训练方式。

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

`train.json` 的 `smpl_residual` 记录时间节点数、实际更新的顶点和时间节点组合数，以及位移模长的均值和最大值。仅有残差的模型使用 `instantdrive-smpl-residual-1` 文件格式。加载、分层导出和合成请使用支持此版本的代码。旧模型继续使用 `instantdrive-1`。

## nuScenes 推拉物体

`--include-pushables` 保留 `movable_object.pushable_pullable` 标注，追加在其他实例之后以保持行人编号。平面累计运动超过 0.5 米且有可用点云的实例可作为独立刚体参与重建。它不参与人体蒙皮。比较有无此开关时，需要分别执行预处理，使用不同目录。无标注或缺乏可用点云的物体无法靠这个开关补全。
