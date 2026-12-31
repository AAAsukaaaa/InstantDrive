# 静态背景、动态目标和轨迹编辑

## 打开一个场景

在项目根目录运行命令。以下示例用 Waymo 066 的轨迹 52。其他数据的 ID 和有效时间段以自己的 `layers.json` 和轨迹表为准。

```powershell
python -m instantdrive train --data D:\workspace\dataset\waymo_processed --scene 066 --profile turbo960 -o outputs\scene066 --verify
python -m instantdrive edit outputs\scene066\layers --actor 52 --camera 0 --frame 0
```

`turbo960` 默认保存可独立编辑的图层。其他档位在训练命令加 `--layers` 即可，`--no-layers` 可以关闭。已训练的 InstantDrive 检查点无需重训。以下命令从旧模型生成一个新的文件夹。

```powershell
python -m instantdrive export-layers outputs\old_run -o outputs\old_layers --frame 20
```

编辑器需要可用的 NVIDIA CUDA 环境、带 Tk 的 Python、Pillow 和图形桌面。可用 `python -m tkinter` 测试 Tk。无桌面服务器可直接使用 `export-layers`、`export-motion`、`compose`、`render`。导出和合成在 CPU 上执行，渲染需要 CUDA。只打开可信文件。

### 从清单中定位目标

打开 `layers/actors.csv`，按 `kind` 筛选车辆、行人或骑行者。每行的 `id` 与编辑器一致。`frame_ranges` 用首末帧都包含的区间记录轨迹，多个区间之间有空格。例如 `10..28 35..46` 表示 29 至 34 帧没有轨迹。`enabled` 决定是否显示整个目标，隐藏后仍保留原始有效区间。

`preview_frame` 和 `preview_camera` 给出目标中心投进画面、距离较近的观察点。实际画面可能有遮挡。中心未落在任何相机画幅时，两列留空。索引只供查询，编辑实例请改对应的 PLY 或轨迹，重新导出时会刷新清单。旧版分层文件夹可以直接继续使用。

## 在预览窗口里编辑

1. 从下拉框或画面的 ID 标记选择目标。点“定位目标”跳到它的中心落在相机画幅内且距离较近的一帧。遮挡可能使它没有完整露出。切换“原始、合成、静态、动态、所选”可检查分层。左右键切帧，空格播放或暂停。
2. 默认滑块修改整条有效轨迹。X、Y、Z 是场景坐标下的米，轴向由序列首帧自车定义，X 向前、Y 向左、Z 向上。朝向按度绕各帧自己的原点和世界 +Z 轴调整。勾选“隐藏目标”可以暂时移除一个实例，取消即可恢复原可见区间。
3. 需要随时间改变位置时，在起始帧点“打点”，移到另一帧后滑动滑块，再到结束帧调回 0。勾选“关键帧”时，滑动即新增或更新当前帧的局部偏移。“删点”清除该帧的偏移记录，不会删除高斯点。平移线性插值，朝向沿短弧插值，首尾以外保持最近关键帧的数值。整条轨迹的调整会叠加到插值结果上。未标注的时间段保持不可见。
4. 在“合成”或“静态”视图右击道路、路牌或建筑表面选择**静态**高斯。先用青色预览检查范围，再调选区半径、位移、亮度或隐藏，点“应用”。选区按三维球体内的高斯中心确定，表面拾取是渲染深度估计。细杆、天空、遮挡边界附近宜先缩小半径。可以选择亮度、红绿蓝通道、暖色或冷色。
5. 切到“所选”视图，只显示当前目标。右击车身或人体，选择该目标的局部区域。例如选择“红色”并增大颜色增量，检查这一小块是否随目标运动。笔刷只改变该 ID 的局部高斯，坐标系随物体移动。已绑定骨骼的顶点可以改色、限制尺度和隐藏，坐标跟随骨骼。Ctrl+Z 撤回最近一次静态或动态笔刷操作。
6. 移动车辆后如果出现边缘拉丝，用“所选”视图右击出现拉丝的部位。放大选区，调节“单点尺度上限”。可先试 0.25 米，再逐渐缩小。它限制球内每个高斯三条主轴各自的标准差，中心和轨迹保持不变。小于上限的轴保持不变。0 表示关闭此次限制。过小会产生空洞，应用前检查多个帧和相机。静态层也可使用此功能。
7. Ctrl+S 或“保存场景副本”将完整结果写入输入图层旁的 `edits/edit_日期_时间/`，内有 `model.pt`、`layers/` 和 `changes.json`。预览“所选”时保存也会保留其他物体。打开新副本可以继续编辑。操作记录相对于当次打开的图层，请在同一份输入上重放一次。原件保留。

### 移动后保持当前相机的观察角

如果车辆横移后露出了缺少观测的侧面，选一帧能看到车辆的画面，点“保持观察角”。编辑器将相机中心到物体中心的两条射线投影到水平面，计算移动前后的夹角，设置偏航使该帧的水平观察方向相对车身保持一致。目标位置不变。此操作会改变车在世界里的朝向，要求车辆与车道严格平行时应自行核对。

普通模式调整整条轨迹的基础偏航。关键帧模式只写入当前帧，保留已有平移，其他帧按既有插值规则过渡。如果物体与相机的距离变化很大，可在多个时刻分别打点。此功能以选定帧和相机为准，其他相机和帧仍可能看到未重建好的区域。

## 保存和恢复小型操作记录

反复试改时，点击“保存记录”或按 Ctrl+Shift+S，编辑器只在输出目录下写入 `changes_日期_时间.json`，无需复制模型。它记录偏移与转向、关键帧、可见性、静态与动态笔刷顺序，以及当前相机、帧和选中 ID。点击“打开记录”或按 Ctrl+O 可继续调整。打开记录会替换当前的调整，重复打开同一份记录不会累加位移。Ctrl+Z 可按原顺序撤回笔刷。

用原始输入图层打开操作记录，例如在 PowerShell 里执行以下命令。相机、帧或 ID 也可通过 `--camera`、`--frame`、`--actor` 在启动时指定。

```powershell
$Run = 'outputs\scene066'
$Log = Get-ChildItem "$Run\edits\changes_*.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m instantdrive edit "$Run\layers" --changes $Log.FullName
```

同一场景重新训练后高斯中心和顺序可能变化，尤其要保留笔刷记录对应的原始图层。场景 ID、时间范围和目标 ID 会检查，软件无法仅凭场景编号区分同一段数据的不同训练。Ctrl+S 生成的完整副本已经应用操作，继续编辑这个副本时直接打开它的 `layers` 即可。

## 无界面操作

```powershell
$L = "outputs\scene066\layers"
python -m instantdrive render $L --static-only --camera 0 --frames 0 --images --no-video -o outputs\bg
python -m instantdrive render $L --dynamic-only --camera 0 --frames 0 --images --no-video -o outputs\fg
python -m instantdrive render $L --only 52 --camera 0 --frames 0 --images --no-video -o outputs\car
python -m instantdrive render $L --hide 52 --camera 0 --frames 0 --images --no-video -o outputs\hidden
python -m instantdrive compose $L --move 52 0 -1.65 0 --yaw 52 -12 --frame 0 -o outputs\changed
python -m instantdrive render outputs\changed --camera 0 --frames 0 20 --images --no-video -o outputs\preview
python -m instantdrive export-layers outputs\changed -o outputs\changed\layers --frame 0
```

`--hide` 和 `--only` 可以列出多个已知 ID。多辆车分别平移或转向时，重复使用 `--move`、`--yaw`，每个 ID 每类变换一次。只导出某一帧的所有活动目标时可以用 `compose ... --frame N`，另存的 `dynamic.json` 记录每个 ID 的点索引区间。原始图层和新输出目录请分开。

也可以在 UTF-8 文件 `motion.json` 中保存以下内容。每个关键帧的顺序为帧号、X、Y、Z 和偏航角。帧号从零开始，严格递增。

```json
{
  "scene": "066",
  "static": [],
  "changes": [{
    "id": 52,
    "hidden": false,
    "translation_m": [0, 0, 0],
    "yaw_deg": 0,
    "keyframes": [[0, 0, 0, 0, 0], [35, 0, -1.65, 0, -12], [80, 0, 0, 0, 0]]
  }]
}
```

```powershell
python -m instantdrive compose $L --changes motion.json -o outputs\motion
```

## 按帧导出世界坐标下的动态层

在外部 3DGS 编辑器里，将 `static.ply` 和下面导出的 `144.ply` 放在同一原点、保持相同单位，就能看到第 144 帧的背景和动态目标。无须逐个设置物体坐标。只需一辆车时可以用 `--only 52`，导出多个目标时可列出多个 ID。输出目录必须是新的。

```powershell
python -m instantdrive export-motion outputs/scene066/layers --frames 0 55 144 -o outputs/motion
python -m instantdrive export-motion outputs/scene066/layers --frames 144 --only 52 --move 52 0 -0.85 0 -o outputs/car52
python -m instantdrive export-motion outputs/scene066/layers --changes outputs/edit/changes.json --only 52 -o outputs/edited_track
```

- 训练时默认保存一份静态层和所有实例的可编辑源文件。每帧一个世界坐标 PLY 的批量导出是可选的额外操作，耗时另计。它最多缓存 128 MiB 的重复顶点和姿态相关数据。
- 帧号从 0 开始。去掉 `--frames` 输出完整序列，066 画质档全目标的 199 帧约需 5 GiB。按需选择帧和目标可减少存储。未启用或当前帧不在有效区间的目标会被跳过，整帧无目标时保留零点 PLY。
- `sequence.json` 记录场景、单位、目标类别以及每帧点数和文件名。每帧的 `tracks` 中，`begin` 是该 ID 的首点下标，`end` 是下一个区间的起点。索引从 0 开始。
- 逐帧文件已应用轨迹、形变和该帧的颜色残差。静态层、天空、相机曝光和编辑后使用的原始观察方向引用没有写入动态 PLY。外部工具的着色可能与内置渲染不同。
- `--changes` 使用同一版输入图层保存的操作记录，导出动态层时忽略静态笔刷。也可直接给 `--move` 和 `--yaw`。单帧 PLY 的修改只影响那一帧。要让修改跟随整条轨迹，请编辑原始实例或在编辑器里改动后再导出。

## 图层文件与外部编辑

整个 `layers/` 文件夹可移到另一台安装 InstantDrive 的机器。导入外部 3DGS 编辑器时，请保留原件，在副本上操作。

| 文件 | 内容与用途 |
| --- | --- |
| `actors.csv` | 实例索引，包含对应的 PLY、轨迹、颜色和形变文件的相对路径。 |
| `layers.json` | 图层清单，记录 ID、类别、开关、点数、所有相对路径和快照的帧号。`translation_m`、`yaw_deg`、`enabled` 分别控制轨迹平移、旋转和可见性。 |
| `static.ply` | 世界坐标下的静态高斯。可用支持 3DGS 的工具裁切、删除、移动、修改颜色或增加点。 |
| `actors/00052.ply` | 单个实例的局部高斯，用来编辑形状和外观。文件名是补零后的真实轨迹 ID。 |
| `actors/00052.json` | 逐帧的 `visible` 与 `object_to_world`。行优先存储的 4×4 刚体变换左乘列向量，前三行最后一列为平移。改这里可以直接给出完整新轨迹。 |
| `actors/*.rgb.npz` | 动态高斯随时间变化的颜色残差和原始点位。残差维度为时间节点数 × 目标点数 × 3。 |
| `actors/*.npz` | 可变形目标的时空形变系数，或绑定人体的骨骼、权重和关节索引。刚体没有这一份额外形变参数。 |
| `dynamic.ply` | 某一帧全部有效目标的世界坐标快照，已应用运动、形变与该帧的颜色残差。`layers.json` 的 `snapshot.tracks` 提供各 ID 的半开点索引范围。 |
| `environment.pt` | 天空贴图、相机、曝光、外观参考姿态和球谐编码布局等。完整场景需要保留。 |

- 重新合成读取静态和各实例的 PLY、轨迹及附属文件，`dynamic.ply` 只供单帧查看或交给外部工具。默认快照在有效轨迹数最多的帧中取中间一帧。可以使用 `--frame` 指定。没有可见目标时快照为零点。
- PLY 为小端二进制，属性使用 float32。包含 `x/y/z`、法向占位、`f_dc_0..2`、`f_rest_0..44`、`opacity`、`scale_0..2` 和 `rot_0..3`。高阶球谐按 R、G、B 各 15 个系数排列，尺度为对数值，不透明度为 logit，四元数顺序是 wxyz。跨工具编辑请保留 3DGS 属性。普通 XYZ/RGB 点云无法还原这些信息。
- 修改局部点位时，同点数请保留顺序。增删刚体或形变目标的点后，颜色残差按原始局部坐标的最近邻重新匹配。清空目标请用 `enabled=false`。SMPL 绑定的 6,890 个顶点必须保留顺序和绑定位置。编辑后重新量化高阶球谐可能有微小差异。
- 替换轨迹请保留每帧记录和合法刚性旋转。重放静态命令时，`static` 中的每项给出 `center_m`、`radius_m`，可附加 `translation_m`、`rgb_delta`、`hidden` 和 `max_scale_m`。按数组顺序对当时的场景应用。动态笔刷记录在 `actor_brushes` 数组中，每项额外提供整数 `id`，位置与位移使用目标的未变形局部坐标。重放使用包含原始点位和原始轨迹的那份分层目录。
- “静态”含静止物体、未形成独立轨迹的区域和独立天空。“动态”只含建模成功的活动实例。天空不在 `static.ply` 中。外部编辑器的投影、球谐和曝光可能与联合渲染器有差异。两张分层 RGB 相加无法恢复正确遮挡，应在三维中合成。

### 从训练阶段限制单个动态高斯的尺寸

如果经常要移动、隐藏车辆，可在一次新的训练里试用 `--max-actor-scale 0.65`。这条命令给每个动态高斯的三条主轴分别设置 0.65 米的标准差上限。上限只直接作用于动态高斯的尺度，车辆轨迹和静态点仍参与联合优化，迭代次数保持不变。

```powershell
python -m instantdrive train --data D:/workspace/dataset/waymo_processed --scene 066 --profile turbo960 --max-actor-scale 0.65 -o outputs/bounded066 --verify
```

不传参数时沿用各档位原来的设置。传入时可选 0.001 到 1000 米，覆盖档位中的动态点上限。程序在初始化和每次适用的 CUDA 优化器更新中约束目标点，最后核查实际最大值，在 `train.json` 中记录 `actor_scale_override_m` 与 `max_actor_scale_m`。上限太小会削弱稀疏物体的表面覆盖，建议先在副本中试调再重训。

### 修整动态层中拖得很长的高斯

把画面切到“动态”，寻找离开车身很远的细长色带。再切换到“所选”，确认它属于哪个实例。先用“单点尺度上限”在局部试小范围调整，把同一时刻的合成结果与相机原图比较。这个上限指高斯在主轴上的标准差，单位为米。

已知目标 ID 时，也能用操作记录复现。下面的示例作用于 19 号物体局部坐标原点 8 米内的高斯，仅收缩标准差超过 2 米的轴。将其保存为 JSON，用 `--changes` 读入对应的 066 源图层。不同模型的异常目标 ID、点数、空间位置和尺度会变化。

```json
{
  "scene": "066",
  "frame": 144,
  "camera": 0,
  "selected": 19,
  "changes": [],
  "actor_brushes": [
    {"id": 19, "center_m": [0, 0, 0], "radius_m": 8, "max_scale_m": 2}
  ]
}
```

在一份 066 画质档上，对全部实例中超过 2 米的 11 个点做尺度修整，整图 PSNR 从 34.678 降至 34.660 dB。左上方拖影缩短，但部分原相机视角变差。建议保留原始层，检查调整前后各相机的结果，再决定是否保存。

## 移走车辆后检查遮挡区域

目标移走后，原先一直被遮挡的路面可能出现空洞、残色或阴影。可以从尚未移动、隐藏车辆的原始场景生成一份单独的局部路面估计。以下例子只用于 066 的前车。

```powershell
python -m instantdrive estimate-road $L --actor 52 --frame 0 --camera 0 -o outputs\road066
python -m instantdrive edit outputs\road066\layers --actor 52 --frame 0
```

该操作假设局部路面近似平面，并从已重建的邻域推算纹理。`estimate.json` 记录估计范围和高斯数量，`surface.ply` 保存新增的表面。没有采集到的纹理、车底阴影、标线和其他被遮挡物体可能与真实场景不同。陡坡、立体路口和行人不适合这项操作。重建测评只使用原模型。
