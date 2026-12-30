"""Opt-in integration test for a CUDA machine, using no dataset assets."""

import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


def make_fixture(root):
    for name in (
        "ego_pose",
        "intrinsics",
        "extrinsics",
        "lidar",
        "images",
        "sky_masks",
        "dynamic_masks/all",
        "instances",
    ):
        (root / name).mkdir(parents=True)
    frames = 8
    rng = np.random.default_rng(13)
    tracks = {}
    for idx, cls in enumerate(("Vehicle", "Pedestrian", "Cyclist")):
        poses = np.tile(np.eye(4), (frames, 1, 1))
        poses[:, 0, 3] = 12 + idx
        poses[:, 1, 3] = np.linspace(-1, 1, frames) + (idx - 1) * 4
        tracks[str(idx)] = {
            "class_name": cls,
            "frame_annotations": {
                "obj_to_world": poses.tolist(),
                "frame_idx": list(range(frames)),
                "box_size": [[1.8, 1.6, 2.0]] * frames,
            },
        }
    (root / "instances/instances_info.json").write_text(json.dumps(tracks), encoding="utf-8")
    wall = rng.uniform([23, -16, -9], [25, 16, 9], (15000, 3))
    for camera in range(5):
        extrinsic = np.eye(4)
        extrinsic[1, 3] = (camera - 2) * 0.08
        np.savetxt(root / "extrinsics" / f"{camera}.txt", extrinsic)
        np.savetxt(root / "intrinsics" / f"{camera}.txt", [460, 460, 384, 256, 0, 0, 0, 0, 0])
    for t in range(frames):
        np.savetxt(root / "ego_pose" / f"{t:03d}.txt", np.eye(4))
        centers = [
            np.asarray(track["frame_annotations"]["obj_to_world"][t])[:3, 3] for track in tracks.values()
        ]
        points = np.vstack(
            [wall] + [c + rng.uniform([-0.12, -0.58, -0.85], [0.12, 0.58, 0.85], (350, 3)) for c in centers]
        )
        lidar = np.zeros((len(points), 14), np.float32)
        lidar[:, 3:6] = points
        name = root / "lidar" / f"{t:03d}.bin"
        if t % 2:
            name.with_suffix(".bin.gz").write_bytes(gzip.compress(lidar.tobytes()))
        else:
            lidar.tofile(name)
        for camera in range(5):
            rgb = np.full((512, 768, 3), 100, np.uint8)
            rgb[:86] = [128, 175, 221]
            rgb[:, ::16] += 16
            sky = np.zeros((512, 768), np.uint8)
            sky[:86] = 255
            dyn = np.zeros_like(sky)
            for i, c in enumerate(centers):
                u = int(384 - 460 * (c[1] - (camera - 2) * 0.08) / c[0])
                dyn[220:292, u - 26 : u + 26] = 255
                rgb[220:292, u - 26 : u + 26, i] = 215
            base = f"{t:03d}_{camera}"
            Image.fromarray(rgb).save(root / "images" / (base + ".jpg"))
            Image.fromarray(dyn).save(root / "dynamic_masks" / "all" / (base + ".png"))
            Image.fromarray(sky).save(root / "sky_masks" / (base + ".png"))


@unittest.skipUnless(
    os.environ.get("INSTANTDRIVE_TEST_CUDA") == "1", "Set INSTANTDRIVE_TEST_CUDA=1 for the full CUDA test"
)
class GPUIntegration(unittest.TestCase):
    def test_fit_reload_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "007"
            out = Path(tmp) / "model"
            make_fixture(root)
            cli = [sys.executable, "-m", "instantdrive"]
            subprocess.run(
                [
                    *cli,
                    "train",
                    "--data",
                    str(root),
                    "--output",
                    str(out),
                    "--profile",
                    "compact",
                    "--steps",
                    "1600",
                    "--verify",
                ],
                check=True,
            )
            subprocess.run([*cli, "verify", str(out)], check=True)
            subprocess.run(
                [
                    *cli,
                    "render",
                    str(out),
                    "--output",
                    str(out / "render"),
                    "--frames",
                    "2",
                    "7",
                    "--images",
                    "--no-video",
                    "--evaluate",
                    str(root),
                ],
                check=True,
            )
            report = json.loads((out / "train.json").read_text())
            self.assertEqual(report["distinct_views"], 40)
            self.assertEqual(report["updates_verified"], 1600)
            self.assertEqual(report["finite_faults"], 0)
            self.assertLessEqual(report["peak_points"], report["point_limit"])
            self.assertEqual(report["tracked_by_class"], {"Vehicle": 1, "Pedestrian": 1, "Cyclist": 1})
            self.assertTrue(json.loads((out / "verify.json").read_text())["passed"])
            self.assertEqual(len(list((out / "render").glob("*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
