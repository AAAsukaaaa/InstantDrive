# Edit a reconstructed scene

[中文](editing.zh-CN.md) · [Deployment](deployment.md) · [Example edit log](../examples/vehicle_066.json)

The editable unit is a complete `layers/` directory. It contains a world-space background, local actor Gaussians, motion tracks, deformation or skinning data, colors and camera/environment parameters. Keep an original copy. A single `dynamic.ply` is only one baked timestamp.

## 1. Choose the scene and actor

In PowerShell, train a new scene or use an existing checkpoint. Every output should be new.

```powershell
python -m instantdrive train --data D:\datasets\waymo_processed --scene 066 --profile turbo960 --steps 41400 --layers -o outputs\scene066 --verify
python -m instantdrive verify outputs\scene066
python -m instantdrive edit outputs\scene066\layers --actor 52 --camera 0 --frame 144
```

For an already trained model, use this command instead of training again.

```powershell
python -m instantdrive export-layers outputs\old_run -o outputs\old_layers --frame 20
```

The `turbo960` profile writes layers by default. Add `--layers` to other profiles or `--no-layers` to skip export. The GUI requires a CUDA-capable workstation, Tk, Pillow and a desktop. Run `python -m tkinter` if you need to test Tk. CPU-only machines can still export layers, bake dynamic PLY files and compose modified scenes. Rendering needs CUDA.

```powershell
$L = 'outputs/scene066/layers'
Import-Csv "$L/actors.csv" | Select-Object id,kind,points,frame_ranges,preview_camera,preview_frame
python -m instantdrive edit $L --actor 52 --frame 144 --camera 0
```

Read `actors.csv` to locate the actor's ID and active ranges. For example, `10..28 35..46` excludes frames 29 through 34. The preview frame and camera are suggestions based on the projected center, which can be occluded. In our 000 sequence, track 54 appears in frames 166–197. Frame 190 on camera 0 is a good start. In our 066 sequence, use vehicle 52 on camera 0 at frame 144. IDs depend on your data. The CSV is a lookup table. Change the source files or use the editor to modify the scene.

### Edit a six-camera sequence

After [training the mini example](deployment.md#choose-a-data-path), check `layers/actors.csv`. In this conversion of `scene-0655`, the vehicle with ID 11 is active on frames 0 through 40. It is visible in the rear camera at frame 0. IDs depend on the input. Substitute a valid track, camera and time range if your CSV differs. In Bash, compare the same original and edited views.

```bash
L=outputs/mini-0655-turbo/layers
D=outputs/mini-edits
python -m instantdrive render "$L" --camera 5 --frames 0 1 2 --images --no-video -o "$D/original"
python -m instantdrive compose "$L" --move 11 0 -0.6 0 --yaw 11 -4 --frame 0 -o "$D/moved"
python -m instantdrive render "$D/moved" --camera 5 --frames 0 1 2 --images --no-video -o "$D/modified"
python -m instantdrive export-layers "$D/moved" --frame 0 -o "$D/moved/layers"
python -m instantdrive export-motion "$D/moved/layers" --only 11 --frames 0 1 2 -o "$D/track11"
```

Compare `original/000_5.png` and `modified/000_5.png`. The move translates the track by −0.6 m along world Y and changes its yaw by −4 degrees. Here `--frame 0` selects the baked snapshot. To vary the transform over time, use keyframes. Open the untouched `$L` to start over, or open `$D/moved/layers` to continue. For an interactive session, run `python -m instantdrive edit "$L" --camera 5 --frame 0 --actor 11`.

The same time index means different durations. Ten intervals span 1 s for Waymo and 5 s for mini. Camera 5 is rear-facing on nuScenes. Waymo ends at camera 4. `render --fps` changes playback speed. It does not resample trajectories or add observations. Review the `dataset`, `camera_count` and `fps` fields in new exports. Use the unmodified source when replaying the same edit log to avoid applying an edit twice.

## 2. Use the desktop editor

1. Choose a track from the list or click a displayed ID. Use the locate button to jump to a candidate view. Inspect the original, composite, static, dynamic and selected-actor modes. Arrow keys step through frames and space toggles playback.
2. Sliders change the whole track by default. In the Waymo world frame, X points forward at the first ego pose, Y left and Z up. Translation is in metres. Positive yaw rotates around world +Z in degrees about the actor origin. Toggle visibility without losing the original frame intervals.
3. For a time-varying edit, enable keyframes and set a zero offset at the beginning, move or rotate at the middle, then set a zero offset at the end. Removing a keyframe does not delete Gaussian points. Translation interpolates linearly and heading follows the shorter arc. The nearest keyframe holds outside the range. Global motion and keyframe offsets add. Unannotated gaps remain hidden.
4. In the composite or static view, right-click a road, sign or building surface. Check the highlighted sphere before changing its radius, position, color, brightness, visibility or maximum Gaussian axis. Picking uses estimated surface depth. Start small near thin objects and occlusion boundaries.
5. In selected-actor mode, right-click the body of a vehicle or person. Local brushes follow that instance. A bound body vertex can be recolored, limited in scale or hidden. Its location follows the skeleton. **Ctrl+Z** reverses the last brush operation. Use the keyframe controls for trajectory edits.
6. If an actor leaves a streak after translation, inspect the dynamic layer alone. Apply a local axis limit to the affected region. A value such as 0.25 m caps the standard deviation along each principal axis. Smaller values can leave holes. Inspect adjacent frames and cameras before saving. Setting this brush parameter to 0 disables the limit.
7. To preserve the apparent horizontal viewing angle after translation, use the heading-alignment control. It derives a yaw correction from the original and edited camera-to-actor bearings. This changes the physical orientation of the vehicle. Check lane alignment. In keyframe mode this affects only the selected keyframe. Other views may still expose unsupported surfaces.

### Check the two layers independently

On 066, select vehicle 52 and open the front camera at frame 144. For other inputs choose a clearly visible vehicle. The strong colors in this exercise make the two selections easy to inspect.

1. In the static view, right-click the road to the right of the vehicle. Try a 0.68 m radius and a warm color increment of 0.44. Apply the brush and switch to the dynamic view. Check that the vehicles have retained their colors.
2. In the selected-actor view, right-click the rear of vehicle 52. Try a 0.63 m radius and a cool color increment of 0.48. Switch to the composite and move through time. The warm mark should stay on the road and the cool mark should move with the car.
3. Use Ctrl+Shift+S before undoing the edits if you want to keep a record. Press Ctrl+Z once to restore the car while keeping the road mark. Press it a second time to restore the road.

We used the [Quality seed 0 result](benchmark-4090.md) to check the front camera at frames 110, 144 and 178. After saving the edited scene and reopening its exported layers, all three 8-bit images matched the preview pixel for pixel. Replay a brush log on the very same source layers, as Gaussian positions and ordering can change between fits.

## 3. Save a copy or replay a log

| Shortcut | Result |
| --- | --- |
| Ctrl+S | New directory under `edits/` next to the original layers, containing `model.pt`, `layers/` and `changes.json`. Even in solo view, the entire scene is saved |
| Ctrl+Shift+S | Small JSON record of transforms, keyframes, brush settings and order, visibility and view selection |
| Ctrl+O | Replace current edits with a saved log on the same source layers |

`edit -o DIR` chooses the parent for future saves. Reopen a full copy through its own layer directory. Applying its changes file a second time can move an object twice. For log replay, use the original input directory, including the same fit and point ordering. A retrained scene with the same ID can have different points.

```powershell
$Run = 'outputs\scene066'
$Log = Get-ChildItem "$Run\edits\changes_*.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m instantdrive edit "$Run\layers" --changes $Log.FullName
```

## 4. Reproduce one edit on a headless server

These Bash commands use the [included JSON](../examples/vehicle_066.json) on the output of the README's server example. Track 52 moves 0.85 m towards negative world Y, turns −4° between frames 110 and 134, stays there until frame 154 and returns by frame 178. This is an editing example without a lane or traffic-rule check.

```bash
L=outputs/066-quality/layers
E="outputs/edit_$(date +%Y%m%d_%H%M%S)"
J=examples/vehicle_066.json
python -m instantdrive render "$L" --camera 0 --frames 110 144 178 --images --no-video -o "$E/original"
python -m instantdrive render "$L" --changes "$J" --camera 0 --frames 110 144 178 --images --no-video -o "$E/preview"
python -m instantdrive compose "$L" --changes "$J" --frame 144 -o "$E/copy"
python -m instantdrive export-layers "$E/copy" --frame 144 -o "$E/copy/layers"
python -m instantdrive render "$E/copy" --camera 0 --frames 110 144 178 --images --no-video -o "$E/reload"
python -m instantdrive export-motion "$L" --changes "$J" --frames 110 144 178 --only 52 -o "$E/baked"
```

Compare `original/144_0.png` with `preview/144_0.png`. Preview and reload should match. Frames 110 and 178 should return to the original pose. The saved `copy/model.pt` contains the edit. Use `copy/layers` for further editing. `baked/144.ply` contains only the requested actor at that timestamp.

PowerShell also supports per-layer previews and direct composition.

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

`--hide` and `--only` accept multiple IDs. Use one `--move` and one `--yaw` per ID and repeat those flags for other actors. `compose --frame N` writes a single dynamic snapshot and `dynamic.json` with the actor point ranges. The `render` command accepts the entire layer folder if you want a preview without saving a new model.

## 5. Export dynamic frames and use external tools

```powershell
python -m instantdrive export-motion outputs/scene066/layers --frames 0 55 144 -o outputs/motion
python -m instantdrive export-motion outputs/scene066/layers --frames 144 --only 52 --move 52 0 -0.85 0 -o outputs/car52
python -m instantdrive export-motion outputs/scene066/layers --changes examples/vehicle_066.json --only 52 -o outputs/edited_track
```

Combine `static.ply` and `144.ply` in a 3DGS editor with the same coordinate origin and units. The files use world space. Omit `--frames` to bake an entire sequence. This can consume several GiB. Invisible actors are skipped. A frame without active actors receives a zero-point PLY. `sequence.json` identifies half-open point ranges `[begin, end)` for each actor in each frame.

| Component | Coordinates and editing rules |
| --- | --- |
| `layers.json` | Track IDs, flags, relative paths, snapshot and per-actor translation, yaw and visibility |
| `static.ply` | Static Gaussians in world space. Crop or edit on a copy. Sky is stored separately |
| `actors/00052.ply` | Local geometry and appearance before applying the actor motion |
| `actors/00052.json` | Per-frame `visible` and row-major `object_to_world`. The rigid 4×4 transform multiplies a column vector. Translation is in the last column |
| `actors/*.npz` | Deformation coefficients or skinning weights, joints and bone motion when applicable |
| `actors/*.rgb.npz` | Time-dependent appearance residuals and original local coordinates, when available |
| `dynamic.ply` | One world-space preview. Editing it does not change source tracks |
| `environment.pt` | Sky, calibration, exposure, reference poses and spherical harmonic layout |

The binary little-endian PLY files use float32 attributes. Preserve the 3DGS properties, including `f_dc_0..2`, `f_rest_0..44`, log scales, logit opacity and WXYZ rotations. Higher-order coefficients are grouped into 15 values per channel. A plain XYZ/RGB export discards essential information. External renderers can differ in shading and projection. A sum of two RGB layers cannot reconstruct the depth ordering of the scene.

Keep the original point order when moving existing actor points. If counts change, rigid and deformable actors match time-dependent colors by nearest original local position. For SMPL actors, keep all 6,890 vertices at the bound locations in the original order. Use visibility to hide a full track. Re-encoding higher-order coefficients can introduce small changes.

Keyframes are strictly increasing lists of `[frame, dx, dy, dz, yaw]`. An edit log requires a matching scene string and a `changes` array. Static brush entries use `center_m` and `radius_m` with optional `translation_m`, `rgb_delta`, `hidden` and `max_scale_m`. Actor brushes add an integer `id` and use local, undeformed coordinates. Preserve the recorded `brush_order`. Dynamic-only baking skips static operations.

### Edit skinned actors and pushables

A [post-skinning displacement model](smpl-residual.md) stores `body_residual` in the actor deformation NPZ alongside bones and skinning data. Keep every sidecar, vertex count and vertex ordering when transferring or editing a scene. Translate, rotate or hide the track to preserve local motion. An independently tracked Pushable has its own ID. Hiding or moving a person will leave that object in place, so apply paired edits explicitly when needed. On a train-only subset use the compact training frame numbers from `split.json`.

## 6. Occlusions and quality checks

A removed vehicle may uncover residual color, a hole or unobserved texture. For a vehicle on a locally planar road, estimate an independent road copy from the original, unmoved scene. The method extrapolates nearby texture. Unseen markings, shadows and objects remain uncertain.

```bash
python -m instantdrive estimate-road "$L" --actor 52 --frame 144 --camera 0 -o "$E/road"
python -m instantdrive render "$L" --changes "$J" --camera 0 --frames 110 134 144 154 178 --images --no-video -o "$E/raw-comparison"
python -m instantdrive render "$E/road/layers" --changes "$J" --camera 0 --frames 110 134 144 154 178 --images --no-video -o "$E/road-preview"
# Desktop sessions only
python -m instantdrive edit "$E/road/layers" --changes "$J"
```

Compare the two copies of `144_0.png` before changing the trajectory. In the tested 066 scene, moving track 52 revealed window and taillight colors at its previous location. The estimated road reduced these remnants. Inspect the crosswalk, texture and shadow at both ends of the motion as well. Use the original model for reconstruction scores.

`estimate.json` records the estimate and `surface.ply` contains the added surface. Avoid using this approximation on pedestrians, steep slopes or multilevel roads. For training-time size constraints, add `--max-actor-scale 0.65` to `train`. The limit applies to dynamic Gaussian standard deviations at initialization and updates. The accepted range is 0.001–1000 m. Inspect both edited and original views for quality changes.

Compare static renders before and after a pure actor transformation. Unless you changed the background, the static layer should be unchanged. Inspect the selected actor across views and frames. Replay its JSON against the original and compare to the saved copy. The training `verify` command checks original reference images and should not be used to validate a modified scene.

## 7. Transfer between machines

Use your SSH alias and the actual run directory. Preserve all relative paths and binary sidecars. On Windows, a typical download of a private input for editing is shown below.

```powershell
$Dest = 'outputs/066-from-server'
if (Test-Path $Dest) { throw 'Choose a new destination.' }
New-Item -ItemType Directory -Path $Dest | Out-Null
scp -r my-server:/path/to/InstantDrive/outputs/066-quality/layers "$Dest/"
if ($LASTEXITCODE) { throw 'Transfer failed' }
python -m instantdrive edit "$Dest/layers" --actor 52 --frame 144 --camera 0
```

If the remote still has the matching source layers, you can transfer a small changes file back for `compose --changes`. Direct edits to PLY, trajectory or sidecar files require the corresponding full scene copy. Only open trusted inputs. Keep model and data files out of the public repository.
