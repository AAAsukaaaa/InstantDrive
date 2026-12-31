"""Optional local cache of decoded training inputs. No learned state or optimizer is reused."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from .waymo import mask_folder, prepare


def signature(args):
    """Use the selected source paths, sizes, nanosecond mtimes and decoder settings."""
    root = args.input.resolve()
    masks = mask_folder(root)
    inputs = [
        root / "ego_pose",
        root / "extrinsics",
        root / "intrinsics",
        root / "lidar",
        root / "images",
        root / "sky_masks",
        root / "instances",
        masks / "all",
        masks / "human",
    ]
    source = []
    for folder in inputs:
        if folder.is_dir():
            with os.scandir(folder) as items:
                for item in items:
                    if item.is_file():
                        info = item.stat()
                        source.append(
                            (str(folder.relative_to(root)), item.name, info.st_size, info.st_mtime_ns)
                        )
    record = root / "input_validation.json"
    if record.is_file():
        info = record.stat()
        source.append(("", record.name, info.st_size, info.st_mtime_ns))
    options = [
        "instantdrive-waymo-inputs-1",
        str(root),
        args.seed,
        args.width,
        args.decode,
        getattr(args, "support_radius", 0),
        args.vehicle_cap,
        args.deform_cap,
        args.adaptive_vehicles,
        args.matte_rays,
        bool(args.matte_weight),
        np.__version__,
        cv2.__version__,
        sorted(source),
    ]
    key = hashlib.sha256(json.dumps(options, separators=(",", ":")).encode())
    for rel in ("waymo.py", "input_cache.py", "csrc/boxes.cpp"):
        key.update((Path(__file__).parent / rel).read_bytes())
    return key.hexdigest()[:24]


def _store(root, key, values, tracks):
    meta, cameras, xyz, rgb = values
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".preparing-") as folder:
        tmp = Path(folder) / "prepared"
        tmp.mkdir()
        np.save(tmp / "xyz.npy", xyz, allow_pickle=False)
        np.save(tmp / "colors.npy", rgb, allow_pickle=False)
        for i, c in enumerate(cameras):
            np.save(tmp / f"rgb{i}.npy", c.rgb, allow_pickle=False)
            np.save(tmp / f"mask{i}.npy", c.mask_bits, allow_pickle=False)
            np.save(tmp / f"pose{i}.npy", c.cam_to_worlds.numpy(), allow_pickle=False)
            idx = np.array([(len(r), d, int(active)) for r, d, active in c.ray_sets], dtype=np.int64)
            np.save(tmp / f"index{i}.npy", idx, allow_pickle=False)
            np.save(tmp / f"rays{i}.npy", np.concatenate([r for r, _, _ in c.ray_sets]), allow_pickle=False)
        for track in meta["tracks"]:
            name = f"track_{int(track['id'])}.npz"
            shutil.copyfile(tracks / name, tmp / name)
        (tmp / "scene.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")
        try:
            tmp.rename(root / key)
        except OSError:
            # Another process may have completed the same input pack first.
            if not (root / key / "scene.json").is_file():
                raise


def _restore(entry, args):
    import torch

    def read(name, dtype, shape):
        a = np.load(entry / f"{name}.npy", mmap_mode="c", allow_pickle=False)
        if a.dtype != dtype or a.shape != shape or not a.flags.c_contiguous:
            raise ValueError(f"Invalid cached {name} array")
        return a

    meta = json.loads((entry / "scene.json").read_text(encoding="utf-8"))
    n = meta["frames"]
    if len(meta["cameras"]) != 5 or meta["source"] != args.input.name or n < 2:
        raise ValueError("Stale or invalid scene input pack")
    cameras = []
    for i, cam in enumerate(meta["cameras"]):
        shape = (n, cam["height"], cam["width"])
        index = read(f"index{i}", np.int64, (n, 3))
        if np.any(index < 0) or np.any(index[:, 1] > index[:, 0]):
            raise ValueError("Invalid cached ray offsets")
        rays = read(f"rays{i}", np.int32, (int(index[:, 0].sum()), 2))
        groups = np.split(rays, index[:, 0].cumsum()[:-1])
        camera = SimpleNamespace(
            rgb=read(f"rgb{i}", np.uint8, (*shape, 3)),
            mask_bits=read(f"mask{i}", np.uint8, shape),
            cam_to_worlds=torch.from_numpy(read(f"pose{i}", np.float32, (n, 4, 4))),
            ray_sets=[(r, int(z[1]), bool(z[2])) for r, z in zip(groups, index)],
        )
        cameras.append(camera)
    xyz = np.load(entry / "xyz.npy", mmap_mode="c", allow_pickle=False)
    if xyz.dtype != np.float32 or xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Invalid cached 3D samples")
    rgb = read("colors", np.uint8, xyz.shape)
    for track in meta["tracks"]:
        name = f"track_{int(track['id'])}.npz"
        shutil.copyfile(entry / name, args.cache / name)
    args.people = meta["human_masks"]
    meta.update(seed_points=args.points, voxel_m=args.voxel)
    return meta, cameras, xyz, rgb


def prepared_inputs(args):
    start = perf_counter()
    if not args.input_cache:
        return prepare(args), "off"
    root = args.input_cache.resolve()
    key = signature(args)
    entry = root / key
    if (entry / "scene.json").is_file():
        try:
            values = _restore(entry, args)
        except (OSError, ValueError, KeyError, EOFError, TypeError, IndexError) as exc:
            print("Unreadable input cache. Preparing from source.", exc, flush=True)
            return prepare(args), "bypass"
        status = "hit"
    else:
        values = prepare(args)
        if signature(args) != key:
            raise RuntimeError("Scene inputs changed while reading. Retry on a stable dataset.")
        try:
            _store(root, key, values, args.cache)
            status = "created"
        except OSError as exc:
            print("Could not save optional input cache.", exc, flush=True)
            status = "bypass"
    values[0]["preparation_seconds"] = perf_counter() - start
    print("Input cache", status, key, flush=True)
    return values, status
