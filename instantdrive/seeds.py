"""Stable voxel selection on the CUDA device, with deterministic per-scene sampling."""

from time import perf_counter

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
