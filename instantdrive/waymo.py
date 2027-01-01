"""Load legacy Waymo inputs and InstantDrive Waymo / nuScenes scenes.

Camera axes, track-local coordinates and movement thresholds follow DriveStudio.
This module operates directly on the preprocessed files. It imports no dataset
loader from other repositories and never writes inside the scene.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from .body import make_smpl

try:
    from isal import isal_zlib as zlib
except ImportError:
    import zlib

OPENCV_TO_WAYMO = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def resolve_scene(root, scene=None):
    root = Path(root).expanduser().resolve()
    if scene is not None:
        key = str(scene)
        if key.isdecimal():
            key = key.zfill(3)
        elif not re.fullmatch(r"scene-[0-9]{4}", key):
            raise ValueError("Expected a numeric scene ID or a nuScenes name such as scene-0061")
        if root.name != key or not (root / "ego_pose").is_dir():
            root = root / key
    required = [
        "ego_pose",
        "intrinsics",
        "extrinsics",
        "images",
        "sky_masks",
        "lidar",
        "instances/instances_info.json",
    ]
    absent = [s for s in required if not (root / s).exists()]
    if absent:
        raise FileNotFoundError(
            f"Missing {', '.join(absent)} in {root}. Pass the scene folder or --data ROOT --scene ID."
        )
    return root


def mask_folder(path):
    for name in ("fine_dynamic_masks", "dynamic_masks"):
        folder = path / name
        if (folder / "all").is_dir():
            return folder
    raise FileNotFoundError(f"No dynamic mask directory in {path}")


def read_pixels(path, mode):
    # imdecode also accepts non-ASCII paths on Windows.
    result = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), mode)
    if result is None:
        raise ValueError(f"Cannot decode {path}")
    return result


def calibration(path, index, scale):
    with Image.open(path / "images" / f"000_{index}.jpg") as image:
        width, height = image.size
    w, h = round(width * scale), round(height * scale)
    intrinsics = np.loadtxt(path / "intrinsics" / f"{index}.txt").ravel()
    if len(intrinsics) < 9 or not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0:
        raise ValueError(f"Invalid focal length or distortion for camera {index}")
    fx, fy, cx, cy = intrinsics[:4]
    k = np.array(
        [[fx * w / width, 0, cx * w / width], [0, fy * h / height, cy * h / height], [0, 0, 1]], np.float32
    )
    d = np.asarray(intrinsics[4:9], np.float32)
    extrinsics = np.loadtxt(path / "extrinsics" / f"{index}.txt").reshape(4, 4) @ OPENCV_TO_WAYMO
    return (w, h), k, d, extrinsics, (width, height)


class CameraBuffers:
    def __init__(self, path, index, ego, scale, people, decode, exposure=None):
        self.root, self.cam_id, self.decode_mode = path, index, decode
        self.people = people
        self.masks = mask_folder(path)
        # Cache only proven empty masks and compare the entire encoded image.
        # Valid across remaps, threads and frames. Bound memory for unusual datasets.
        self.empty_masks = set()
        self.size_wh, self.k, self.d, ext, self.source_wh = calibration(path, index, scale)
        self.WIDTH, self.HEIGHT = self.size_wh
        poses = ego @ ext if exposure is None else exposure[:, index]
        self.cam_to_worlds = torch.from_numpy(poses.astype(np.float32))
        self.maps = cv2.initUndistortRectifyMap(self.k, self.d, None, self.k, self.size_wh, cv2.CV_16SC2)
        shape = (len(ego), self.HEIGHT, self.WIDTH)
        self.rgb = np.empty((*shape, 3), np.uint8)
        self.mask_bits = np.empty(shape, np.uint8)
        self.depth = [None] * len(ego)
        self.ray_sets = [None] * len(ego)
        self.reduction = cv2.IMREAD_REDUCED_COLOR_4 if scale <= 0.25 else cv2.IMREAD_REDUCED_COLOR_2
        if decode == "area" or scale > 0.5:
            self.reduction = cv2.IMREAD_COLOR

    def decode(self, t):
        name = f"{t:03d}_{self.cam_id}"

        def mask(path, bit):
            encoded = path.read_bytes()
            if encoded in self.empty_masks:
                return
            arr = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE)
            if arr is None:
                raise ValueError(f"Cannot decode {path}")
            if cv2.countNonZero(arr) == 0:
                if len(encoded) <= 65536 and len(self.empty_masks) < 16:
                    self.empty_masks.add(encoded)
                return
            interp = cv2.INTER_NEAREST if bit == 1 else cv2.INTER_AREA
            arr = cv2.resize(arr, self.size_wh, interpolation=interp)
            arr = cv2.remap(arr, *self.maps, interpolation=cv2.INTER_LINEAR)
            cv2.threshold(arr, 0, bit, cv2.THRESH_BINARY, dst=arr)
            cv2.bitwise_or(self.mask_bits[t], arr, dst=self.mask_bits[t])

        path = self.root / "images" / (name + ".jpg")
        if self.decode_mode == "pil":
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB").resize(self.size_wh, Image.Resampling.BILINEAR))
        else:
            bgr = read_pixels(path, self.reduction)
            if bgr.shape[1::-1] != self.size_wh:
                bgr = cv2.resize(bgr, self.size_wh, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cv2.remap(rgb, *self.maps, interpolation=cv2.INTER_LINEAR, dst=self.rgb[t])
        self.mask_bits[t].fill(0)
        mask(self.root / "sky_masks" / (name + ".png"), 1)
        mask(self.masks / "all" / (name + ".png"), 2)
        if self.people:
            mask(self.masks / "human" / (name + ".png"), 4)


def actors(path, frames, origin, smpl_model, *, rigid_accessories=False):
    """Same time base, local frame, box size and movement thresholds as DriveStudio."""
    tracks = json.loads((path / "instances/instances_info.json").read_text())
    hpath = path / "humanpose/smpl.pkl"
    human = {}
    if smpl_model:
        import joblib

        if not hpath.is_file() or not smpl_model.is_file():
            raise FileNotFoundError("SMPL mode requires both a trusted model and humanpose/smpl.pkl")
        human = {int(k): v for k, v in joblib.load(hpath).items()}
    objects = {}
    for name, v in sorted(tracks.items(), key=lambda kv: int(kv[0])):
        i = int(name)
        kind = v["class_name"]
        a = v["frame_annotations"]
        t = np.asarray(a["frame_idx"], dtype=int)
        if len(t) < 2:
            continue
        if np.any(np.diff(t) <= 0) or t[0] < 0 or t[-1] >= frames:
            raise ValueError((name, "Invalid timestamps"))
        world = np.array(a["obj_to_world"]).reshape(-1, 4, 4)
        local = (origin @ world).astype(np.float32)
        coords = world[:, :2, 3] if kind == "Pushable" else local[:, :3, 3]
        length = float(np.linalg.norm(np.diff(coords, axis=0), axis=-1).sum())
        # Luggage can be temporarily parked. Keep its independent observations.
        if not (rigid_accessories and kind == "Pushable") and length <= (1.0 if kind == "Vehicle" else 0.5):
            continue
        size = np.asarray(a["box_size"], np.float32).mean(0)
        pose = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))
        pose[t] = local
        valid = np.zeros(frames, bool)
        valid[t] = True
        node = "RigidNodes" if kind in ("Vehicle", "Pushable") else "DeformableNodes"
        if kind == "Pedestrian" and i in human:
            mask = human[i]["valid_mask"].numpy().astype(bool) & valid
            if mask.sum() >= 2 and np.linalg.norm(np.diff(pose[mask, :3, 3], axis=0), axis=-1).sum() > 0.5:
                node = "SMPLNodes"
        if kind not in ("Vehicle", "Pedestrian", "Cyclist", "Pushable") or np.any(size <= 0):
            raise ValueError((i, kind, size))
        objects[i] = {
            "kind": kind,
            "node": node,
            "length": length,
            "poses": pose,
            "valid": valid,
            "size": size,
        }
    return objects, human


def project_frame(
    path, t, ego, cameras, objects, seed, projector=None, support_radius=0, *, compact=False, surround=False
):
    binary = path / "lidar" / f"{t:03d}.bin"
    if compact:
        xyz = np.load(binary.with_suffix(".npy"), allow_pickle=False)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype != np.float32:
            raise ValueError("Expected a float32 XYZ point array")
        raw = len(xyz)
        if surround:
            xyz = xyz[np.sum(xyz[:, :2] ** 2, axis=1) < 80**2]
        else:
            xyz = xyz[(xyz[:, 0] > -2) & (xyz[:, 0] < 80)]
    else:
        if binary.is_file():
            a = np.fromfile(binary, np.float32)
        else:
            a = np.frombuffer(
                zlib.decompress(binary.with_suffix(".bin.gz").read_bytes(), 31), dtype=np.float32
            )
        records = a.reshape(-1, 14)
        raw = len(records)
        if projector is not None:
            from _instantdrive import crop_lidar

            gathered, keep = crop_lidar(records)
            xyz = gathered[:keep]
        else:
            xyz = records[:, 3:6]
            xyz = xyz[(xyz[:, 0] > -2) & (xyz[:, 0] < 80)]
    xyz = np.ascontiguousarray(xyz @ ego[:3, :3].T + ego[:3, 3], dtype=np.float32)
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    visible = np.zeros(len(xyz), bool)
    bits = np.zeros(len(xyz), np.uint8)
    for cam in cameras:
        K, C = cam.k, cam.cam_to_worlds[t].numpy()
        uvz = (xyz - C[:3, 3]) @ (K @ C[:3, :3].T).T
        if projector is not None:
            cam.depth[t] = projector(uvz, cam.rgb[t], cam.mask_bits[t], rgb, visible, bits)
            continue
        x, y, z = uvz.T
        idx = np.flatnonzero((z > 0.2) & (x >= 0) & (x < cam.WIDTH * z) & (y >= 0) & (y < cam.HEIGHT * z))
        u, v = (uvz[idx, :2] / z[idx, None]).astype(np.int32).T
        u, v = np.minimum(u, cam.WIDTH - 1), np.minimum(v, cam.HEIGHT - 1)
        if cam.depth[t] is None:
            cam.depth[t] = np.empty((cam.HEIGHT, cam.WIDTH), np.float32)
        depth = cam.depth[t]
        depth.fill(np.inf)
        np.minimum.at(depth, (v, u), z[idx])
        depth[np.isinf(depth)] = 0
        same = z[idx] < depth[v, u] + 0.15
        idx, u, v = idx[same], u[same], v[same]
        visible[idx] = True
        rgb[idx] = cam.rgb[t, v, u]
        bits[idx] |= cam.mask_bits[t, v, u]
    seen = np.flatnonzero(visible)
    parts = {}
    active = [i for i, x in objects.items() if x["valid"][t]]
    if active:
        mat = np.stack([objects[i]["poses"][t, :3] for i in active])
        half = np.stack([objects[i]["size"] for i in active]) * 0.5
        bounds = np.ascontiguousarray(
            np.c_[
                mat.reshape(len(mat), 12),
                (np.abs(mat[:, :, :3]) @ half[:, :, None])[:, :, 0] + 1.0e-4,
                1.0 / half,
            ],
            dtype=np.float32,
        )
        pos = xyz[seen].copy(order="C")
        from _instantdrive import assign_boxes

        owner, local = assign_boxes(pos, bounds)
        found = np.flatnonzero(owner >= 0)
        if len(found):
            order = found[np.argsort(owner[found], kind="stable")]
            ids, start = np.unique(owner[order], return_index=True)
            for j, ind in zip(ids, np.split(order, start[1:])):
                parts[active[j]] = (local[ind], rgb[seen[ind]])
            bits[seen[found]] |= 16
            if support_radius:
                from _instantdrive import track_support

                actors_xyz = pos[found]
                for cam in cameras:
                    pose = cam.cam_to_worlds[t].numpy()
                    uvz = (actors_xyz - pose[:3, 3]) @ (cam.k @ pose[:3, :3].T).T
                    track_support(uvz, cam.depth[t], cam.mask_bits[t], support_radius)
    static = seen[bits[seen] == 0]
    if len(static) > 50000:
        static = np.random.default_rng(seed + t).choice(static, 50000, replace=False)
    return xyz[static], rgb[static], parts, [raw, len(xyz), len(seen)]


def pack_rays(depth, labels, max_matte, seed, gather=None):
    """Keep every valid nearest-depth sample and stratify the moving silhouette region."""
    rng = np.random.default_rng(seed)
    flat = depth.reshape(-1)
    if gather is None:
        pixels = np.flatnonzero((flat > 0.01) & (flat < 80.0)).astype(np.int32)
        dynamic = bool((labels & 10).any())
    else:
        pixels, dynamic = gather(depth, labels)
    rng.shuffle(pixels)
    matte = np.empty(0, dtype=np.int32)
    if max_matte and dynamic:
        moving = labels & 10
        ring = cv2.dilate(moving, np.ones((9, 9), dtype=np.uint8))
        matte = np.flatnonzero(ring)
        if len(matte) > max_matte:
            indices = ((np.arange(max_matte) + rng.random(max_matte)) * (len(matte) / max_matte)).astype(
                np.int64
            )
            matte = matte[indices]
        rng.shuffle(matte)
    m = len(pixels)
    rays = np.empty((m + len(matte), 2), dtype=np.int32)
    rays[:m, 0] = pixels
    rays[:m, 1] = flat[pixels].view(np.int32)
    rays[m:, 0] = matte
    if len(matte):
        rays[m:, 1] = (moving.reshape(-1)[matte] > 0).astype(np.float32).view(np.int32)
    return rays, m, dynamic


def accessory_support(pts, rgb):
    """Add only short local edges in rigid track coordinates, never a filled box."""
    from scipy.spatial import cKDTree

    if len(pts) < 4:
        return pts, rgb
    dist, ids = cKDTree(pts).query(pts, k=min(7, len(pts)))
    src = np.broadcast_to(np.arange(len(pts))[:, None], ids.shape)
    sel = (dist > 0.022) & (dist <= 0.125)
    pairs = np.unique(np.sort(np.column_stack((src[sel], ids[sel])), axis=1), axis=0)
    if not len(pairs):
        return pts, rgb
    x, y = pairs.T
    middle = (pts[x] + pts[y]) * 0.5
    # Deterministic 1.5 cm sampling limits duplicate seeds from dense returns.
    keep = np.unique(np.floor(middle / 0.015).astype(np.int32), axis=0, return_index=True)[1]
    keep = np.sort(keep)
    c = ((rgb[x].astype(np.float32) + rgb[y]) * 0.5).round().astype(rgb.dtype)
    return np.vstack((pts, middle[keep])), np.vstack((rgb, c[keep]))


def sample_track(pts, rgb, limit, seed, *, accessory_cap=None):
    """Keep observed returns ahead of interpolated accessory samples."""
    raw = len(pts)
    preserve = 0
    if accessory_cap is not None and raw < accessory_cap:
        # The adaptive vehicle allocation was computed before interpolation.
        # A sparse pushable may use the remainder of its profile cap. The
        # scene-wide budget counts the final actor sizes before static seeding.
        limit = accessory_cap
        preserve = raw
        pts, rgb = accessory_support(pts, rgb)
    if len(pts) <= limit:
        return pts, rgb
    sample = np.random.default_rng(seed).choice(len(pts) - preserve, limit - preserve, replace=False)
    if preserve:
        sample = np.concatenate((np.arange(preserve), preserve + sample))
    return pts[sample], rgb[sample]


def allocate_vehicle_points(counts, cap):
    """Share the same overall rigid budget using observed returns per track."""
    if cap < 1 or any(n < 0 for n in counts.values()):
        raise ValueError("Vehicle counts must be nonnegative and cap positive")
    if not counts:
        return {}
    n = np.asarray(list(counts.values()), dtype=np.int64)
    budget = int(np.minimum(n, cap).sum())
    low = np.minimum(n, max(1, cap // 3))
    high = np.minimum(n, max(cap, 6600))
    weight = np.sqrt(n)
    # Clip both tails. Keep sparse tracks represented and prevent a single
    # nearby object from consuming the entire actor budget.
    left, right = 0.0, float(high.max())
    for _ in range(40):
        mid = (left + right) * 0.5
        if np.clip(mid * weight, low, high).sum() <= budget:
            left = mid
        else:
            right = mid
    raw = np.clip(left * weight, low, high)
    selected = raw.astype(np.int64)
    spare = budget - int(selected.sum())
    eligible = np.flatnonzero(selected < high)
    order = np.argsort((selected - raw)[eligible], kind="stable")
    selected[eligible[order[:spare]]] += 1
    if int(selected.sum()) != budget:
        raise RuntimeError("Could not balance the vehicle point budget")
    return dict(zip(counts, selected.tolist()))


def prepare(a):
    start = perf_counter()
    path = a.input.resolve()
    cache = a.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    frames = len(list((path / "ego_pose").glob("*.txt")))
    if frames < 2 or sorted(p.stem for p in (path / "ego_pose").glob("*.txt")) != [
        f"{i:03d}" for i in range(frames)
    ]:
        raise ValueError("Expected contiguous zero-based frames")
    a.people = (mask_folder(path) / "human").is_dir()
    all_ego = np.stack([np.loadtxt(path / "ego_pose" / f"{t:03d}.txt") for t in range(frames)])
    origin = np.linalg.inv(all_ego[0])
    poses = origin @ all_ego
    ego = poses.astype(np.float32)
    objects, human = actors(
        path, frames, origin, a.smpl_model, rigid_accessories=getattr(a, "rigid_accessories", False)
    )
    val_path = path / "input_validation.json"
    val = json.loads(val_path.read_text()) if val_path.exists() else {}
    surround = val.get("dataset") == "nuscenes"
    nc = 6 if surround else 5
    compact = val.get("lidar_format") == "ego_xyz_f32"
    if surround and not compact:
        raise ValueError("nuScenes requires compact XYZ input")
    exposure = None
    if surround:
        absolute = np.load(path / "camera_poses.npy", allow_pickle=False)
        if absolute.shape != (frames, nc, 4, 4) or not np.isfinite(absolute).all():
            raise ValueError("Invalid nuScenes camera poses")
        exposure = origin @ absolute
        # Derive the scale from the stored sensor width, including cropped extracts.
        with Image.open(path / "images" / "000_0.jpg") as sensor:
            a.scale = a.width / sensor.width
    cameras = [CameraBuffers(path, j, poses, a.scale, a.people, a.decode, exposure) for j in range(nc)]

    from _instantdrive import project_cloud, ray_indices

    def frame(t):
        for cam in cameras:
            cam.decode(t)
        points = project_frame(
            path,
            t,
            ego[t],
            cameras,
            objects,
            a.seed,
            project_cloud,
            a.support_radius,
            compact=compact,
            surround=surround,
        )
        for j, cam in enumerate(cameras):
            cam.ray_sets[t] = pack_rays(
                cam.depth[t],
                cam.mask_bits[t],
                a.matte_rays if a.matte_weight else 0,
                a.seed + nc * t + j,
                ray_indices,
            )
            cam.depth[t] = None
        return points

    print(f"Reading {frames} frames, {frames * nc} views, {a.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        init = pool.submit(make_smpl, objects, human, cameras, cache, a.smpl_model)
        chunks = list(pool.map(frame, range(frames)))
        init.result()
    for c in cameras:
        del c.depth
    counts = np.sum([c[3] for c in chunks], axis=0).tolist()
    if val_path.exists() and (
        val["frames"] != frames or val["images"] != frames * nc or val["lidar_points"] != counts[0]
    ):
        raise ValueError("Raw input coverage does not match the validation record")
    tracks, ignored = [], []
    budgets = {}
    if a.adaptive_vehicles:
        observed = {
            i: sum(len(row[2][i][0]) for row in chunks if i in row[2])
            for i, o in objects.items()
            if o["node"] == "RigidNodes"
        }
        budgets = allocate_vehicle_points(observed, a.vehicle_cap)
    for i, o in objects.items():
        hits = [(t, c[2][i]) for t, c in enumerate(chunks) if i in c[2]]
        if o["node"] != "SMPLNodes" and not hits:
            ignored.append(
                {"id": i, "kind": o["kind"], "reason": "no projected LiDAR sample in moving box"}
            )
            continue
        if hits:
            pts, rgb = [np.concatenate(x) for x in zip(*(x for _, x in hits))]
        else:
            pts = np.empty((0, 3), np.float32)
            rgb = np.empty((0, 3), np.uint8)
        raw_count = len(pts)
        accessory = o["kind"] == "Pushable" and getattr(a, "rigid_accessories", False)
        limit = {"RigidNodes": a.vehicle_cap, "SMPLNodes": 4096, "DeformableNodes": a.deform_cap}[o["node"]]
        pts, rgb = sample_track(
            pts, rgb, budgets.get(i, limit), a.seed + i, accessory_cap=a.vehicle_cap if accessory else None
        )
        np.savez(
            cache / f"track_{i}.npz",
            pts=pts,
            colors=rgb.astype(np.float32) / 255.0,
            poses=o["poses"],
            valid=o["valid"],
            size=o["size"],
        )
        tracks.append(
            {
                "id": i,
                "kind": o["kind"],
                "node": o["node"],
                "length_m": o["length"],
                "raw_points": raw_count,
                "points": 6890 if o["node"] == "SMPLNodes" else len(pts),
                "lidar_frames": len(hits),
                "active_frames": int(o["valid"].sum()),
            }
        )
    if not tracks:
        raise ValueError(
            "This release requires at least one moving track with camera-visible LiDAR or a body prior."
        )
    cams = [
        {
            "id": j,
            "height": c.HEIGHT,
            "width": c.WIDTH,
            "source_wh": list(c.source_wh),
            "K": c.k.tolist(),
            "distortion": c.d.tolist(),
            "images": frames,
        }
        for j, c in enumerate(cameras)
    ]
    xyz, rgb = (np.concatenate([chunk[k] for chunk in chunks]) for k in (0, 1))
    meta = {
        "source": path.name,
        "dataset": val.get("dataset", "waymo"),
        "fps": val.get("fps", 2.0 if surround else 10.0),
        "frames": frames,
        "images": nc * frames,
        "cameras": cams,
        "lidar_counts": counts,
        "human_masks": a.people,
        "seed_points": a.points,
        "voxel_m": a.voxel,
        "seed": a.seed,
        "tracks": tracks,
        "unobserved": ignored,
        "preparation_seconds": perf_counter() - start,
        "scale": a.scale,
    }
    print(meta["dataset"], "inputs ready", counts, "seconds", meta["preparation_seconds"])
    for kind in ("Vehicle", "Pedestrian", "Cyclist", "RigidNodes", "SMPLNodes", "DeformableNodes"):
        sub = [x for x in tracks if kind in (x["kind"], x["node"])]
        print(kind, len(sub), sum(x["points"] for x in sub))
    print("Without returns", len(ignored))
    return meta, cameras, xyz, rgb
