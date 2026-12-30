# How the model works

## A joint update

The Python entry point resolves the scene and chooses a resource profile. Image decoding, undistortion, box assignment and LiDAR projection happen on the CPU. The CUDA backend then fits one set of parameters from a common sequence of camera observations. There is no static pretraining checkpoint to exchange between repositories.

1. `waymo.py` expresses ego poses and annotated boxes in the first ego coordinate system. Each per-frame LiDAR return is depth-tested against the five calibrated cameras. `csrc/boxes.cpp` assigns a return to at most one box. The most central normalized point wins an overlap. Sky, moving masks and object samples are excluded from background seeds.
2. `seeds.py` selects static voxel samples on CUDA. `motion.py` packs tracks in a fixed prefix of the Gaussian array. Vehicles have rigid local coordinates. Deformable tracks add time-varying offsets on three spatial axes. If a user supplies a licensed template and compatible poses, eligible pedestrians use linear blend skinning with 24 joints and up to four influences per vertex. Unobserved boxes without a usable body prior are reported.
3. `views.py` assembles the five-camera sampling schedule, image pyramids, mask bits, depth rays, object transforms, sky texture and camera parameters. It verifies that every input view participates in the run. The training loss and the multiscale structure kernels read the same three RGB planes.
4. `csrc/drive.cu`, `motion.cuh` and `drive_pose.cuh` bind these buffers into the rasterizer. Before splatting, the motion kernel evaluates active tracks at the selected timestamp. Both exact-count and speculative tile binning use the projected depths of the deformed points. The rasterizer depth-sorts all visible layers together.
5. The learned sky is weighted by residual transmittance. A per-view affine correction precedes the image loss. Backward kernels combine photometric, depth, mask and silhouette supervision and update appearance, geometry, camera and actor parameters. The current implementation uses one CUDA scene per process and batches of one or two equally sized views.
6. Densification and Morton reordering protect the entire actor prefix. The storage budget includes the temporary children of candidate splits. When a proposed expansion exceeds the budget, the backend deterministically subsamples complete parent proposals and retries before allocating storage. A bounded retry falls back to pruning for that event. This prevents unbounded background growth while retaining the active object points.
7. `checkpoint.py` stores active tensors, including the complete last block of quantized spherical harmonics, and reconstructs object-to-camera matrices using the same CUDA arithmetic on reload. Training targets, scratch space and Adam moments are omitted. `render.py` writes video or raw PNG files and can evaluate original-view RGB errors.

## Memory and time on a laptop

The `fast960` schedule uses the original 960-pixel target width on every update, with separate 640- and 443-row camera groups for Waymo. Pixel coverage is audited per input image. On a 41,400-update run the first part samples pairs of like-sized cameras. The rest samples one full view at a time. The smaller early batch window reduces the total number of camera samples relative to the server profile. The optimizer never terminates early based on elapsed time.

A view contributes one three-bit label for sky, motion and human supervision. Every group of 64 labels is represented by one signed 32-bit value if uniform, or a byte offset and 32 bytes of packed labels otherwise. A separate offset table indexes the valid depth and sampled silhouette rays for each image. Only a small batch of frames is staged at once during upload.

Rigid tracks share the same vehicle budget as uniform capping. The fast profile allocates more of that budget to tracks with more observed LiDAR returns, proportional to their square root between per-track limits. GPU warps skip empty projection and sparse optimizer work. Rigid forces and torques accumulate directly into each track. The full per-point deformation adjoint remains active for deformable and template-backed tracks.

The optional `--input-cache` stores the untrained decoded arrays, calibrated poses, sampled rays, LiDAR seeds and track inputs under a separate local directory. Files are grouped by source location, filenames, sizes and nanosecond modification times, input settings and loader version. It is intended for trusted, unchanged local data. If files were edited in place while preserving size and timestamp, use a fresh cache folder. This cache does not support body templates. Keep it outside the dataset and the repository. Cache hits still perform voxel selection and a complete new fit.

## Invariants and limits

- Each frame has five views in the fixed order used by the Waymo loader. A view ID is `5 * frame + camera`.
- Tracks are retained according to accumulated movement in the annotated coordinates. The threshold is 1 m for vehicles and 0.5 m for pedestrians and cyclists.
- A track is inactive in missing frames. For template-backed bodies, a missing pose estimate within an active track can reuse the nearest available local pose with the current annotated heading.
- The renderer loads the native InstantDrive inference format. Existing DriveStudio training checkpoints, raw TFRecords and generic COLMAP directories are outside the current loader.
- Camera shifts are useful for visualization. A shifted render is not a ground-truth observation.
- The point limit bounds the Gaussian population. Image storage still scales with scene length, and ray and sorting buffers vary with the data. Memory use is measured separately from the point count.
- `--verify` checks reconstruction from serialized parameters. It measures fidelity to the trained model. It does not establish reconstruction quality against unseen views.

## Source provenance

The Gaussian rasterizer, schedules and storage originate from the pinned InstantGS revision in [NOTICE](../NOTICE). The data and motion modules adapt the conventions of DriveStudio's Waymo loader and scene representations. New code includes the fused actor path, bounded densification, independent packaging, input validation and inference state. The optional SMPL branch uses only locally supplied model values. No template or trained actor is stored in Git.
