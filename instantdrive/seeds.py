"""Stable voxel selection on the CUDA device, with deterministic per-scene sampling."""

import hashlib
import tempfile
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import torch


def draw(meta, points, colors):
    start = perf_counter()
    rng = np.random.default_rng(meta["seed"])
    perm = rng.permutation(len(points))
    # Compute the voxel boundaries with the reference float32 division.
    xyz = torch.from_numpy(points).cuda()
    # CUDA may replace division by multiplication by a rounded reciprocal.
    # A single changed voxel changes the length of the random draw.
    cell = torch.from_numpy(np.floor(points / meta["voxel_m"]).astype(np.int32)).cuda().long()
    cell -= cell.amin(0)
    stride = cell.amax(0) + 1
    code = (cell[:, 0] * stride[1] + cell[:, 1]) * stride[2] + cell[:, 2]
    del cell, stride
    order = torch.from_numpy(perm).cuda()
    values, indices = torch.sort(code[order], stable=True)
    first = torch.ones_like(indices, dtype=torch.bool)
    first[1:] = values[1:] != values[:-1]
    unique = order[indices[first]]
    select = rng.choice(len(unique), min(len(unique), meta["seed_points"]), replace=False)
    keep = unique[torch.from_numpy(select).cuda()]
    picked = xyz[keep].cpu().numpy()
    rgb = torch.from_numpy(colors).cuda()[keep].cpu().numpy()
    if not np.isfinite(picked).all() or len(picked) < 1000:
        raise ValueError("Invalid LiDAR seeds")
    box = np.quantile(picked, [0.02, 0.98], axis=0)
    box[1, 2] = max(box[1, 2], 20.0)
    meta.update(seed_points=len(picked), aabb=box.tolist(), seed_selection_sec=perf_counter() - start)
    print("CUDA voxel selection", len(picked), "points,", meta["seed_selection_sec"], "s")
    return meta, picked, rgb


def prepared_seeds(meta, points, colors, entry):
    """Cache only the stable LiDAR draw. No trained Gaussians or weights."""
    if entry is None:
        return draw(meta, points, colors), "off"
    start = perf_counter()
    # entry already fingerprints the source, decoder, actor sampling and seed.
    fields = (
        meta["seed"],
        meta["seed_points"],
        meta["voxel_m"],
        len(points),
        np.__version__,
        str(torch.__version__),
    )
    digest = hashlib.sha256(Path(__file__).read_bytes() + repr(fields).encode()).hexdigest()[:24]
    path = entry / f"seeds-{digest}.npz"
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as src:
                xyz, rgb, box = (src[k] for k in ("xyz", "rgb", "aabb"))
            if (
                xyz.ndim != 2
                or xyz.shape[1] != 3
                or xyz.dtype != np.float32
                or not 1000 <= len(xyz) <= meta["seed_points"]
                or not np.isfinite(xyz).all()
                or rgb.dtype != np.uint8
                or rgb.shape != xyz.shape
                or box.shape != (2, 3)
                or not np.isfinite(box).all()
                or np.any(box[0] > box[1])
            ):
                raise ValueError("Invalid cached voxel draw")
            meta.update(seed_points=len(xyz), aabb=box.tolist(), seed_selection_sec=perf_counter() - start)
            print(
                "Cached voxel selection", len(xyz), "points,", meta["seed_selection_sec"], "s", flush=True
            )
            return (meta, xyz, rgb), "hit"
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
            print("Recomputing invalid cached LiDAR draw.", exc, flush=True)
    result = draw(meta, points, colors)
    try:
        with tempfile.TemporaryDirectory(dir=entry, prefix=".drawing-") as tmp:
            src = Path(tmp) / "seeds.npz"
            np.savez(src, xyz=result[1], rgb=result[2], aabb=np.asarray(meta["aabb"]))
            src.replace(path)
        status = "created"
    except OSError as exc:
        print("Cannot cache LiDAR draw.", exc, flush=True)
        status = "bypass"
    return result, status
