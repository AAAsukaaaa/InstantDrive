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
    if "body_residual" in tensors:
        residual = tensors["body_residual"]
        t = np.float32(frame) * np.float32((len(residual) - 1) / (state["frames"] - 1))
        k = min(int(t), len(residual) - 2)
        w = np.float32(np.clip(t - k, 0, 1))
        xyz += (np.float32(1) - w) * residual[k, slot].numpy() + w * residual[k + 1, slot].numpy()
    return xyz


def _unit_wxyz(data):
    # Local Gaussian rotations are not constrained to unit length during Adam.
    # Normalize once per track, in float64, just as scipy Rotation.from_quat.
    q = data[:, 58:62].astype(np.float64)
    length = np.sqrt(np.einsum("ij,ij->i", q, q))
    if not np.all(length > 0):
        raise ValueError("Zero quaternion in dynamic layer")
    return q / length[:, None]


def motion_cache(state, frames, max_bytes=128 << 20):
    """Share immutable attributes across frames without caching the sequence."""
    if len(frames) < 2:
        return {}
    offsets = state["offsets"]
    repeated = state["tensors"]["valid"][frames].sum(0).numpy() > 1
    cache = {}
    for j in np.flatnonzero(repeated):
        left, right = offsets[j : j + 2]
        size = (right - left) * (ply.WIDTH * 4 + 4 * 8)
        if size <= max_bytes:
            rows = ply.vertices(state["tensors"], left, right)
            cache[int(j)] = rows, _unit_wxyz(rows)
            max_bytes -= size
    return cache


def world_layer(state, actor, frame, cache=None):
    tensors = state["tensors"]
    left, right = state["offsets"][actor : actor + 2]
    if cache is not None and actor in cache:
        source, local = cache[actor]
        data = source.copy()
    else:
        data = ply.vertices(tensors, left, right)
        local = _unit_wxyz(data)
    pose = tensors["poses"][frame, actor].numpy()
    data[:, :3] = local_positions(state, actor, frame) @ pose[:3, :3].T + pose[:3, 3]
    # Left multiplication by this frame's object rotation is a single
    # Hamilton product matrix for every quaternion of the same actor.
    x, y, z, w = Rotation.from_matrix(pose[:3, :3]).as_quat()
    rotation = np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])
    data[:, 58:62] = local @ rotation.T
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


def bake_dynamic(state, path, frame, cache=None):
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
    ply.write_ply(path, cursor, (world_layer(state, j, frame, cache) for j in live))
    return {"path": path.name, "frame": frame, "space": "world", "points": cursor, "tracks": ranges}
