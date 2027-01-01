"""Pick the contributing Gaussian in the selected actor's *local* coordinates."""

from __future__ import annotations

import torch

from .static_edits import SH_C0, brush


def actor_range(state, key):
    ids = [t["id"] for t in state["tracks"]]
    if type(key) is not int or key not in ids:
        raise ValueError("Expected a known integer actor ID for a local edit")
    j = ids.index(key)
    start, end = state["offsets"][j : j + 2]
    return start, end, j >= sum(state["dimensions"][1:3])


def actor_brush(state, tensors, change):
    """A brush cannot cross into another track, even with overlapping local frames."""
    if not isinstance(change, dict):
        raise TypeError("Expected a local point edit")
    edit = dict(change)
    start, end, bound = actor_range(state, edit.pop("id", None))
    if bound and any(edit.get("translation_m", ())):
        raise ValueError(
            "Cannot move individual skinned vertices. Edit the pose or only their color or visibility."
        )
    return brush(tensors, start, edit, end)


def apply_actor_edits(state, edits):
    if not isinstance(edits, list):
        raise TypeError("Expected an array of local point edits")
    for edit in edits:
        if not actor_brush(state, state["tensors"], edit):
            raise ValueError("No Gaussian centers inside the actor brush")


@torch.no_grad()
def pick_actor(renderer, track_id, frame, camera, x, y):
    """Return a local point selected by weighted median index of contributing splats.

    In a solo view, the renderer knows the deformed position and contribution
    of every point. For two thresholds write cumulative weights to red/blue
    and total coverage to green. A ternary search recovers an index in the
    unposed cloud, without inverting a non-rigid deformation.
    """
    w, h = renderer.shapes[camera]
    if not (0 <= x < w and 0 <= y < h):
        return None
    start, end, _ = actor_range(renderer.info, track_id)
    params = renderer.params
    uid = frame * renderer.num_cameras + camera
    dc = params.dc[start:end, 0]
    # Packed SH spans 32 points per block. Restore the shared boundary blocks.
    raw = params.sh_rest.as_strided(((len(params.xyz) + 31) // 32 * 32, 47), (47, 1))
    writable = [dc, raw[start // 32 * 32 : (end + 31) // 32 * 32], renderer._affine[uid]]
    if renderer._tint is not None:
        writable.append(renderer._tint[:, start:end])
    saved = [t.clone() for t in writable]
    try:
        for tensor in writable:
            tensor.zero_()
        index = torch.arange(start, end, device=dc.device)
        dc[:, 1] = 0.5 / SH_C0
        lo, hi = start, end - 1
        while True:
            a, b = (2 * lo + hi) // 3, (lo + 2 * hi) // 3
            dc[:, 0] = ((index <= a).float() - 0.5) / SH_C0
            dc[:, 2] = ((index <= b).float() - 0.5) / SH_C0
            red, coverage, blue = renderer.render(frame, camera)[:, y, x].tolist()
            if coverage < 0.12:
                return None
            if lo == hi:
                return params.xyz[lo].cpu().numpy().copy()
            if red >= 0.5 * coverage:
                hi = a
            elif a == b or blue < 0.5 * coverage:
                lo = b + 1
            else:
                lo, hi = a + 1, b
    finally:
        for target, origin in zip(writable, saved):
            target.copy_(origin)
