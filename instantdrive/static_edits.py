"""Sphere brushes on the static world or a single actor in its local frame."""

from __future__ import annotations

import numpy as np
import torch

EDIT_FIELDS = ("xyz", "dc", "opacity", "scaling")
SH_C0 = 0.28209479177387814


def _triple(value, limit):
    v = np.asarray(value, dtype=np.float64)
    if v.shape != (3,) or not np.isfinite(v).all() or np.max(np.abs(v)) > limit:
        raise ValueError("Invalid vector in point edit")
    return v.tolist()


def operation(
    center_m, radius_m, translation_m=(0, 0, 0), rgb_delta=(0, 0, 0), hidden=False, max_scale_m=0.0
):
    """A sphere selects centers in the *current* scene, after earlier edits."""
    if not (0 < float(radius_m) <= 1000 and type(hidden) is bool):
        raise ValueError("Invalid brush radius or hidden flag")
    if isinstance(max_scale_m, bool) or not (max_scale_m == 0 or 1.0e-5 <= float(max_scale_m) <= 1000):
        raise ValueError("Invalid Gaussian scale limit in meters")
    return {
        **({"max_scale_m": float(max_scale_m)} if max_scale_m else {}),
        "center_m": _triple(center_m, 1.0e6),
        "radius_m": float(radius_m),
        "translation_m": _triple(translation_m, 1.0e4),
        "rgb_delta": _triple(rgb_delta, 1.0),
        "hidden": hidden,
    }


def brush(tensors, start, edit, stop=None):
    """Edit a bounded set of points without reordering or SH requantization."""
    if not isinstance(edit, dict):
        raise TypeError("Expected a point edit object")
    try:
        edit = operation(**edit)
    except TypeError as exc:
        raise ValueError("Bad keys in point edit") from exc
    xyz = tensors["xyz"][start:stop]
    center = xyz.new_tensor(edit["center_m"])
    # Use the same arithmetic order on CPU and CUDA, even on the sphere boundary.
    x, y, z = (xyz - center).square().unbind(1)
    indices = torch.where((x + y + z) <= edit["radius_m"] ** 2)[0] + start
    if len(indices):
        if limit := edit.get("max_scale_m"):
            # Scales are log standard deviations along the local principal axes.
            # Share one host-computed threshold for identical CPU and CUDA replay.
            logs = tensors["scaling"]
            logs[indices] = logs[indices].clamp_max(float(np.log(limit)))
        if edit["hidden"]:
            tensors["opacity"][indices] = -24.0
        if any(edit["translation_m"]):
            tensors["xyz"][indices] += xyz.new_tensor(edit["translation_m"])
        if any(edit["rgb_delta"]):
            tensors["dc"][indices, 0] += xyz.new_tensor([float(d) / SH_C0 for d in edit["rgb_delta"]])
    return len(indices)


def apply_edits(state, edits):
    """Replay in sequence on an independent checkpoint, validating the scene."""
    if isinstance(edits, dict):
        if edits.get("scene", state["scene"]) != state["scene"]:
            raise ValueError("Static edits belong to another scene")
        edits = edits.get("static")
    if not isinstance(edits, list):
        raise TypeError("Expected an array of static edits")
    for edit in edits:
        if not brush(state["tensors"], state["offsets"][-1], edit):
            raise ValueError("No static Gaussian centers in brush")


def pick_static(renderer, frame, camera, x, y):
    """Locate a visible surface with a depth and opacity pass over static Gaussians.

    The caller has hidden all actors. No changes to parameters, SH, sky or
    the photometric transform survive this probe. A bare sky returns None.
    """
    w, h = renderer.shapes[camera]
    if not 0 <= x < w or not 0 <= y < h:
        return None
    uid = frame * renderer.num_cameras + camera
    view = renderer.view[uid]
    g = renderer.params
    start = renderer.info["offsets"][-1]
    # Preserve the *padded* SH block because the actor prefix need not be aligned.
    n = len(g.xyz)
    packed = g.sh_rest.as_strided(((n + 31) // 32 * 32, 47), (47, 1))
    writable = (g.dc[start:], packed, renderer._sky, renderer._affine[uid])
    saved = [v.clone() for v in writable]
    try:
        z = (g.xyz[start:] * view[:3, 2]).sum(1) + view[3, 2]
        z = z.clamp_min_(0)
        for a in writable:
            a.zero_()
        # Estimate depth using a bounded, monotone transform. Refine the median
        # by compositing eight successive ternary partitions, ignoring the sky.
        dc = g.dc[start:, 0]
        dc[:, 0] = (z / (z + 12) - 0.5) / SH_C0
        dc[:, 1] = 0.5 / SH_C0
        dc[:, 2] = -0.5 / SH_C0
        r, a, _ = renderer.render(frame, camera)[:, y, x].tolist()
        if a < 0.15:
            return None
        expected = 12 * r / max(0.0001, a - r)
        lo, hi = 0.0, max(3 * expected, 20.0)
        for _ in range(8):
            one, two = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
            dc[:, 0] = ((z <= one).float() - 0.5) / SH_C0
            dc[:, 2] = ((z <= two).float() - 0.5) / SH_C0
            r, a, b = renderer.render(frame, camera)[:, y, x].tolist()
            if r >= 0.5 * a:
                hi = one
            elif b < 0.5 * a:
                lo = two
            else:
                lo, hi = one, two
        depth = 0.5 * (lo + hi)
        k = renderer.info["cameras"][camera]
        ray = np.linalg.solve(
            np.array(k["K"]), [(x + 0.5) * k["width"] / w, (y + 0.5) * k["height"] / h, 1.0]
        )
        return renderer.center[uid].cpu().numpy() + depth * (view[:3, :3].cpu().numpy() @ ray)
    finally:
        for target, origin in zip(writable, saved):
            target.copy_(origin)
