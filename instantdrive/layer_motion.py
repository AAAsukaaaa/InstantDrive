"""Bake dynamic Gaussians at a timestamp using the inference motion model."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import ply


def _warp(points, knots, t, coord):
    # Same two triangles per time / local-coordinate cell as motion.cuh.
    a = int(np.floor(t))
    b = np.floor(coord).astype(np.int64)
    x, y = np.float32(t - a), coord - b.astype(np.float32)
    for dt, dz, w in (
        (0, 0, 1 - np.maximum(x, y)),
        (1, 1, np.minimum(x, y)),
        (x > y, x <= y, np.abs(x - y)),
    ):
        k, j = a + dt, b + dz
        ok = (k >= 0) & (k < len(knots)) & (j >= 0) & (j < 3) & (w > 0)
        if not ok.any():
            continue
        points[ok] += w[ok, None] * knots[k[ok] if np.ndim(k) else k, j[ok]]


def local_positions(state, actor, frame):
    """Deform a track in object space without altering the trained parameters."""
    tensors = state["tensors"]
    _, cars, fields, _, _, _, knots, axes = state["dimensions"]
    left, right = state["offsets"][actor : actor + 2]
    xyz = tensors["xyz"][left:right].numpy().copy()
    if actor < cars:
        return xyz
    if actor < cars + fields:
        field = tensors["field"][actor - cars].numpy()
        t = np.float32(frame) * np.float32((knots - 1) / max(1, state["frames"] - 1))
        base = xyz * np.float32(tensors["inv_height"][actor])
        for axis, (col, gain) in enumerate(((2, 1.0), (0, 1.6), (1, 2.4))[:axes]):
            _warp(xyz, field[axis], t, base[:, col] * gain + 1)
        return xyz
    # Skeleton vertices use up to four preweighted homogeneous bind vectors.
    slot = actor - cars - fields
    bones = tensors["bones"][frame, slot].numpy()
    joints = tensors["joints"][slot].numpy()
    binding = tensors["binding"][slot].numpy()
    xyz.fill(0)
    for k in range(4):
        weights = binding[:, k]
        nz = weights[:, 3] != 0
        xyz[nz] += np.einsum("nij,nj->ni", bones[joints[nz, k]], weights[nz])
    return xyz


def world_layer(state, actor, frame):
    tensors = state["tensors"]
    left, right = state["offsets"][actor : actor + 2]
    data = ply.vertices(tensors, left, right)
    pose = tensors["poses"][frame, actor].numpy()
    data[:, :3] = local_positions(state, actor, frame) @ pose[:3, :3].T + pose[:3, 3]
    local = Rotation.from_quat(data[:, [59, 60, 61, 58]])
    rot = Rotation.from_matrix(pose[:3, :3]) * local
    data[:, 58:62] = rot.as_quat()[:, [3, 0, 1, 2]]
    # Residuals are in linear combination with the view-dependent SH color.
    # Bake only the view-independent offset. SH directions use the world axes.
    if "temporal_rgb" in tensors:
        tint = tensors["temporal_rgb"].numpy()[:, left:right]
        t = np.float32(frame) * np.float32((len(tint) - 1) / max(1, state["frames"] - 1))
        slot = min(int(t), len(tint) - 2)
        w = np.float32(min(1.0, t - slot))
        residual = tint[slot] + w * (tint[slot + 1] - tint[slot])
        data[:, 6:9] += residual / np.float32(0.28209479177387814)
    return data


def bake_dynamic(state, path, frame):
    """Concatenated world-space layer plus an index of the active track ranges."""
    if not 0 <= frame < state["frames"]:
        raise ValueError("Frame outside scene")
    offsets = state["offsets"]
    live = np.flatnonzero(state["tensors"]["valid"][frame].numpy()).tolist()
    ranges, cursor = [], 0
    for j in live:
        end = cursor + offsets[j + 1] - offsets[j]
        ranges.append({"id": state["tracks"][j]["id"], "begin": cursor, "end": end})
        cursor = end
    ply.write_ply(path, cursor, (world_layer(state, j, frame) for j in live))
    return {"path": path.name, "frame": frame, "space": "world", "points": cursor, "tracks": ranges}
