"""Raw sensors to an atomic, trainable scene. CUDA handles geometry and semantics."""

from __future__ import annotations

import json
import os
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from .segmentation import Segmenter
from .waymo import OPENCV_TO_WAYMO


@dataclass
class Image:
    source: bytes | Path
    size: tuple[int, int]
    intrinsic: np.ndarray
    camera_to_ego: np.ndarray
    ego: np.ndarray
    time: int

    @property
    def pose(self):
        return self.ego @ self.camera_to_ego


@dataclass
class Box:
    token: str
    kind: str
    pose: np.ndarray
    size: list
    moving: bool | None


@dataclass
class Frame:
    ego: np.ndarray
    time: int
    views: list[Image]
    boxes: list[Box]
    cloud: tuple


def tracks(frames):
    by_id = {}
    for t, frame in enumerate(frames):
        for b in frame.boxes:
            item = by_id.setdefault(
                b.token,
                {
                    "id": b.token,
                    "class_name": b.kind,
                    "frame_annotations": {"frame_idx": [], "obj_to_world": [], "box_size": []},
                },
            )
            a = item["frame_annotations"]
            if b.kind != item["class_name"] or (a["frame_idx"] and a["frame_idx"][-1] == t):
                raise ValueError(f"Inconsistent track {b.token}")
            a["frame_idx"].append(t)
            a["obj_to_world"].append(b.pose.tolist())
            a["box_size"].append(b.size)
    # Preserve every existing track ID, including the keys in humanpose/smpl.pkl.
    # Pushables have their own LiDAR tracks, not a Cityscapes person class.
    for token in [k for k, obj in by_id.items() if obj["class_name"] == "Pushable"]:
        by_id[token] = by_id.pop(token)
    moving = set()
    for key, item in by_id.items():
        coords = np.array(item["frame_annotations"]["obj_to_world"])[:, :3, 3]
        if item["class_name"] == "Pushable":
            coords = coords[:, :2]
        distance = np.linalg.norm(np.diff(coords, axis=0), axis=1).sum()
        if distance > (1.0 if item["class_name"] == "Vehicle" else 0.5):
            moving.add(key)
    return dict(enumerate(by_id.values())), moving


CORNERS = np.array(list(product((-0.5, 0.5), repeat=3)))


def project_boxes(view, active):
    """Eight corners in native distorted image coordinates, with camera depths."""
    transform = np.linalg.inv(view.pose) @ np.stack([b.pose for b in active])
    corners = CORNERS * np.array([b.size for b in active])[:, None]
    xyz = corners @ transform[:, :3, :3].transpose(0, 2, 1) + transform[:, None, :3, 3]
    # Skip boxes behind the camera. Limit extrapolation of the distortion
    # polynomial near the focal plane to avoid covering unrelated objects.
    fx, fy, cx, cy = view.intrinsic[:4]
    w, h = view.size
    uv = xyz[:, :, :2] / np.maximum(xyz[:, :, 2:], 0.1)
    uv = np.clip(uv, [-1.5 * cx / fx, -1.5 * cy / fy], [1.5 * (w - cx) / fx, 1.5 * (h - cy) / fy])
    rays = np.concatenate((uv, np.ones_like(uv[:, :, :1])), axis=-1)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    xy = cv2.projectPoints(rays.reshape(-1, 3), np.zeros(3), np.zeros(3), k, view.intrinsic[4:])[0]
    return xy.reshape(-1, 8, 2), xyz[:, :, 2]


def regions(view, boxes, moving, size):
    """Project moving boxes onto the raw (distorted) image before semantic gating."""
    width, height = size
    region = np.zeros((height, width), np.uint8)
    active = [b for b in boxes if (b.token in moving if b.moving is None else b.moving)]
    if not active:
        return region
    xy, depth = project_boxes(view, active)
    w, h = view.size
    xy *= [width / w, height / h]
    lo = np.floor(xy.min(1)).astype(int).clip([0, 0], [width, height])
    hi = np.ceil(xy.max(1)).astype(int).clip([0, 0], [width, height])
    for b, (x, y), (u, v), z in zip(active, lo, hi, depth.max(1)):
        if z > 0.2 and u > x and v > y:
            region[y:v, x:u] |= 1 if b.kind == "Vehicle" else 2
    return region


def decode(root, frame, t, j, moving, size):
    view = frame.views[j]
    data = view.source if isinstance(view.source, bytes) else view.source.read_bytes()
    (root / "images" / f"{t:03d}_{j}.jpg").write_bytes(data)
    mode = cv2.IMREAD_REDUCED_COLOR_2 if size[0] * 2 <= view.size[0] else cv2.IMREAD_COLOR
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    factor = 2 if mode == cv2.IMREAD_REDUCED_COLOR_2 else 1
    if bgr is None or bgr.shape[1::-1] != tuple((n + factor - 1) // factor for n in view.size):
        raise ValueError(f"Invalid JPEG at frame {t}, camera {j}")
    image = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), regions(view, frame.boxes, moving, size)


def save_mask(root, t, camera, size, packed):
    native = cv2.resize(packed, size, interpolation=cv2.INTER_NEAREST)
    for bit, folder in ((1, "sky_masks"), (2, "fine_dynamic_masks/all"), (4, "fine_dynamic_masks/human")):
        mask = ((native & bit) != 0).astype(np.uint8) * 255
        ok, buf = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError(f"Failed to encode mask at {t}, {camera}")
        buf.tofile(root / folder / f"{t:03d}_{camera}.png")
    return np.count_nonzero(packed & 1), np.count_nonzero(packed & 2), np.count_nonzero(packed & 4)


def semantics(scene, root, net, moving, args, pool, poses=None):
    groups = {}
    for j, view in enumerate(scene.frames[0].views):
        w, h = view.size
        size = (args.mask_width, max(32, 32 * round(args.mask_width * h / w / 32)))
        groups.setdefault(size, []).extend((t, j) for t in range(len(scene.frames)))

    # Bound the number of decoded frames waiting on CUDA, even when PNG
    # encoding is much slower or faster than inference.
    def batches():
        for size, indices in groups.items():
            for k in range(0, len(indices), args.batch):
                batch = indices[k : k + args.batch]
                yield (
                    batch,
                    [pool.submit(decode, root, scene.frames[t], t, j, moving, size) for t, j in batch],
                )

    source = batches()
    queue = deque()
    saves = []
    while True:
        while len(queue) < 3 and (job := next(source, None)) is not None:
            queue.append(job)
        if not queue:
            break
        batch, pending = queue.popleft()
        rgb, area = zip(*(f.result() for f in pending))
        cls = net(torch.from_numpy(np.stack(rgb)).cuda())
        gate = torch.from_numpy(np.stack(area)).cuda()
        human = ((cls == 11) | (cls == 12) | (cls == 17) | (cls == 18)) & ((gate & 2) > 0)
        car = (cls >= 13) & (cls <= 15) & ((gate & 1) > 0)
        bits = (cls == 10).byte() | ((human | car).byte() << 1) | (human.byte() << 2)
        if poses is not None:
            bits |= (cls == 11).byte() << 3
        for (t, j), mask in zip(batch, bits.cpu().numpy()):
            if poses is not None:
                poses.observe(t, j, mask)
            saves.append(pool.submit(save_mask, root, t, j, scene.frames[t].views[j].size, mask))
        del pending, rgb, area
    return np.sum([f.result() for f in saves], axis=0).tolist()


def geometry(scene, root, pool, workers):
    frames = scene.frames
    total = 0
    # Bounded prefetch keeps uncompressed range images out of the full-scene cache.
    pending = {}
    for t in range(len(frames)):
        while len(pending) < 2 * workers and t + len(pending) < len(frames):
            i = t + len(pending)
            pending[i] = pool.submit(scene.decode_cloud, frames[i])
        xyz = scene.project(frames[t], pending.pop(t).result())
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid LiDAR frame {t}")
        np.save(root / "lidar" / f"{t:03d}.npy", xyz, allow_pickle=False)
        total += len(xyz)
    return total


def metadata(scene, root):
    for name in (
        "images",
        "lidar",
        "intrinsics",
        "extrinsics",
        "ego_pose",
        "instances",
        "sky_masks",
        "fine_dynamic_masks/all",
        "fine_dynamic_masks/human",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    frames = scene.frames
    if len(frames) < 2 or np.any(np.diff([f.time for f in frames]) <= 0):
        raise ValueError("Need at least two ordered frames")
    first = frames[0].views
    for i, v in enumerate(first):
        np.savetxt(root / "intrinsics" / f"{i}.txt", v.intrinsic)
        np.savetxt(root / "extrinsics" / f"{i}.txt", v.camera_to_ego @ OPENCV_TO_WAYMO.T)
    for t, frame in enumerate(frames):
        np.savetxt(root / "ego_pose" / f"{t:03d}.txt", frame.ego)
        for v, ref in zip(frame.views, first, strict=True):
            if (
                v.size != ref.size
                or not np.allclose(v.intrinsic, ref.intrinsic)
                or not np.allclose(v.camera_to_ego, ref.camera_to_ego)
            ):
                raise ValueError("Calibration changed within a scene")
    if scene.dataset == "nuscenes":
        np.save(root / "camera_poses.npy", np.array([[v.pose for v in f.views] for f in frames]))
    annotations, moving = tracks(frames)
    (root / "instances/instances_info.json").write_text(json.dumps(annotations, allow_nan=False))
    return moving, len(annotations)


def _holdout_offset(every, offset):
    if every == 0 and offset is None:
        return None
    if every < 2 or (offset is not None and not 0 <= offset < every):
        raise ValueError("Use --holdout-every N >= 2 and an optional offset 0 <= K < N")
    return every // 2 if offset is None else offset


def training_split(scene, every, offset):
    """Exclude held frames before computing masks, track IDs, LiDAR or pose priors."""
    offset = _holdout_offset(every, offset)
    if offset is None:
        return scene, None
    from copy import copy

    times = [f.time for f in scene.frames]
    n = len(times)
    if any(a >= b for a, b in pairwise(times)):
        raise ValueError("Holdout requires strictly increasing frame timestamps")
    test = [i for i in range(1, n - 1) if i % every == offset]
    if not test:
        raise ValueError("No interior frames selected by the holdout interval and offset")
    held = set(test)
    train = [i for i in range(n) if i not in held]
    subset = copy(scene)
    subset.frames = [scene.frames[i] for i in train]
    return subset, {"scene": scene.key, "n": n, "train": train, "test": test, "all_us": times}


def convert(scene, dest, net, args, start, pose_net=None):
    if dest.exists():
        raise FileExistsError(f"Scene already exists: {dest}")
    scene, split = training_split(
        scene, getattr(args, "holdout_every", 0), getattr(args, "holdout_offset", None)
    )
    loaded = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(prefix=".ingest-", dir=dest.parent) as temp:
        root = Path(temp) / "scene"
        moving, count = metadata(scene, root)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            points = geometry(scene, root, pool, args.workers)
            cloud_ready = perf_counter()
            poses = None
            if pose_net is not None:
                from .pose import PoseCollector

                poses = PoseCollector(root, scene.frames, moving)
            sky, dyn, human = semantics(scene, root, net, moving, args, pool, poses)
            masks_ready = perf_counter()
            if poses is not None:
                summary = poses.estimate(pose_net, args.pose_batch, pool, args.workers)
        torch.cuda.synchronize()
        end = perf_counter()
        report = {
            "dataset": scene.dataset,
            "source": scene.source,
            "scene": scene.key,
            "frames": len(scene.frames),
            "images": len(scene.frames) * len(scene.names),
            "cameras": scene.names,
            "fps": scene.fps,
            "lidar_points": points,
            "lidar_format": "ego_xyz_f32",
            "tracks": count,
            "moving_tracks": len(moving),
            "mask_width": args.mask_width,
            "mask_pixels": {"sky": sky, "dynamic": dyn, "human": human},
            "gpu": torch.cuda.get_device_name(),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "read_and_startup_sec": loaded - start,
            "geometry_and_labels_sec": cloud_ready - loaded,
            "images_and_masks_sec": masks_ready - cloud_ready,
            "elapsed_sec": end - start,
            "lidar_timestamps_us": [f.time for f in scene.frames],
            "image_timestamps_us": [[v.time for v in f.views] for f in scene.frames],
        }
        if poses is not None:
            report.update(smpl=summary, pose_inference_and_save_sec=end - masks_ready)
        if split is not None:
            (root / "split.json").write_text(json.dumps(split, indent=2), encoding="utf8")
            report["held_out_frames"] = len(split["test"])
        (root / "input_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        os.rename(root, dest)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_us")}), flush=True)


@torch.inference_mode()
def run(args, start):
    if args.mask_width is None:
        args.mask_width = 1280 if args.dataset == "waymo" else 960
    _holdout_offset(args.holdout_every, args.holdout_offset)
    if args.pose_batch < 1:
        raise ValueError("--pose-batch must be positive")
    if args.workers < 1 or args.batch < 1 or args.mask_width % 32 or not 128 <= args.mask_width <= 2048:
        raise ValueError("Use positive workers and batch, mask width 128..2048 divisible by 32")
    args.data = args.data.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if args.dataset == "waymo":
        if args.include_pushables:
            raise ValueError("--include-pushables requires nuScenes annotations")
        from .raw_waymo import Waymo

        if not args.scene.isdecimal() or not args.data.is_file():
            raise ValueError("Pass a TFRecord file and a numeric Waymo scene ID")
        args.scene = args.scene.zfill(3)
    else:
        from .nuscenes import scenes

        if not (args.data / args.version / "scene.json").is_file():
            raise ValueError("Pass an extracted nuScenes root containing samples and version metadata")
    if (
        args.dataset == "nuscenes"
        and args.scene != "all"
        and not (args.scene.startswith("scene-") and len(args.scene) == 10 and args.scene[6:].isdecimal())
    ):
        raise ValueError("Use --scene scene-NNNN or --scene all")
    output.mkdir(parents=True, exist_ok=True)
    if args.scene != "all" and (output / args.scene).exists():
        raise FileExistsError(f"Scene already exists: {output / args.scene}")
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("Preprocessing needs a CUDA-enabled PyTorch and an NVIDIA GPU")
    net = Segmenter(args.segformer.expanduser())
    pose_net = None
    if args.hmr2 is not None:
        from .hmr2 import HMR2

        pose_net = HMR2(args.hmr2.expanduser().resolve(strict=True))
    stream = (
        [Waymo(args.data, args.scene)]
        if args.dataset == "waymo"
        else scenes(args.data, args.version, args.scene, include_pushables=args.include_pushables)
    )
    for scene in stream:
        if Path(scene.key).name != scene.key or scene.key in ("", ".", ".."):
            raise ValueError("Invalid scene name")
        convert(scene, output / scene.key, net, args, start, pose_net)
        start = perf_counter()
