"""Drive one real CUDA training update past the former contributor limit.

This test creates no checkpoint. It runs in its own process because the engine
binds one scene at a time. No changes to the rasterizer or its limits are used.
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from test_cuda import make_fixture

N_NEAR = 131_200


class UpdateChecked(Exception):
    """End the test after a successful optimizer update."""


def seeds(meta, points, colors, entry):
    # Initialize non-coincident points for the ordinary nearest-neighbor pass.
    rng = np.random.default_rng(87)
    xyz = rng.uniform([5, -5, -3], [15, 5, 3], size=(N_NEAR + 1, 3)).astype(np.float32)
    rgb = np.full(xyz.shape, 175, dtype=np.uint8)
    meta.update(seed_points=len(xyz), aabb=[xyz.min(0).tolist(), xyz.max(0).tolist()], seed_selection_sec=0)
    return (meta, xyz, rgb), "off"


@torch.no_grad()
def run_update(scene, opt, schedule):
    from instantdrive.engine import prepare_training_state

    g = scene.gaussians.gaussian_parameters
    views = scene.train_cameras
    offset = views.rigid_count
    pose = views.reference[0]
    inv_fx, inv_fy, cx, cy = views.drive[6][0, :4]

    def at(u, v, depth):
        camera = torch.stack(((u + 0.5 - cx) * inv_fx, (v + 0.5 - cy) * inv_fy, torch.ones_like(cx)))
        return (pose[:3, :3] @ camera) * depth + pose[:3, 3]

    # All these means project to one 16 x 8 tile in camera zero. The near
    # splats cover its left edge and fail the alpha test on the right. Only
    # the final far splat covers the right-hand pixel. Its sorted ordinal
    # must survive both forward compositing and the backward cutoff.
    idx = offset + N_NEAR
    g.xyz[offset:idx] = at(130, 83, 8.0)
    g.xyz[idx] = at(141, 83, 11.0)
    g.scaling[offset : idx + 1].fill_(-4.0)
    g.opacity[offset : idx + 1].fill_(-0.5)
    before = g.dc[idx].clone()
    state = prepare_training_state(scene, opt, schedule)
    state.train_range(1, 1)
    torch.cuda.synchronize()
    counters = views.counters[:3].tolist()
    if counters[1:] != [1, 0]:
        raise AssertionError(f"Expected one finite update, got {counters}")
    after = g.dc[idx]
    if not torch.isfinite(after).all() or torch.equal(before, after):
        raise AssertionError("The far splat after the former cutoff did not receive an update")
    print(
        f"Updated splat behind {N_NEAR} nearer tile entries, DC delta {(after - before).abs().max().item():g}"
    )
    raise UpdateChecked


def main():
    from instantdrive.__main__ import main as cli

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_fixture(root / "000")
        args = [
            "instantdrive",
            "train",
            "--scene",
            "000",
            "--data",
            str(root),
            "--profile",
            "compact",
            "--full-resolution",
            "--steps",
            "1600",
            "-o",
            str(root / "test"),
        ]
        with (
            patch.object(sys, "argv", args),
            patch("instantdrive.train.prepared_seeds", seeds),
            patch("instantdrive.train.prepare_training_state", run_update),
        ):
            try:
                cli()
            except UpdateChecked:
                return
            raise AssertionError("Missing training update")


if __name__ == "__main__":
    main()
