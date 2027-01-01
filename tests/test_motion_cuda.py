"""Data-free CUDA checks for the optional motion models and editable layers."""

import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch
from test_cuda import make_fixture

from instantdrive.checkpoint import RESIDUAL_FORMAT, validate
from instantdrive.layers import compose_layers
from instantdrive.pose import pack


def dummy_body(root, template):
    """Use a synthetic point cloud and star hierarchy, no licensed mesh required."""
    rng = np.random.default_rng(3)
    x = rng.uniform([-0.27, -0.78, -0.18], [0.27, 0.78, 0.18], (6890, 3)).astype("float32")
    weights = np.zeros((6890, 24), np.float32)
    weights[np.arange(len(x)), np.arange(len(x)) % 24] = 1
    reg = np.zeros((24, 6890), np.float32)
    reg[:, :24] = np.eye(24)
    with template.open("wb") as out:
        pickle.dump(
            {
                "v_template": x,
                "weights": weights,
                "J_regressor": reg,
                "kintree_table": np.stack((np.zeros(24, dtype=int), np.arange(24))),
                "shapedirs": np.zeros((6890, 3, 10), np.float32),
                "posedirs": np.zeros((6890, 3, 207), np.float32),
            },
            out,
        )
    poses = root / "humanpose"
    poses.mkdir()
    meta = json.loads((root / "input_validation.json").read_text())
    n = meta["frames"]
    rot = torch.eye(3).repeat(24, 1, 1)
    samples = [(t, 0, rot, torch.zeros(10)) for t in range(n) if t != 3]
    joblib.dump(pack(n, {1: samples}), poses / "smpl.pkl")
    obs = [
        {
            "track": 1,
            "frame": t,
            "camera": c,
            "selected": True,
            "visible": 1,
            "pixels": 450,
            "fraction": 0.55,
            "box": [340, 171, 420, 301],
        }
        for t, c, _, _ in samples
    ]
    (poses / "observations.json").write_text(json.dumps(obs))
    meta["lidar_timestamps_us"] = [500000 * i for i in range(n)]
    (root / "input_validation.json").write_text(json.dumps(meta))


@unittest.skipUnless(os.environ.get("INSTANTDRIVE_TEST_CUDA") == "1", "Set INSTANTDRIVE_TEST_CUDA=1")
class MotionCuda(unittest.TestCase):
    def test_residual_update_and_edit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            root = folder / "scene-0061"
            make_fixture(root, surround=True)
            template = folder / "synthetic.pkl"
            dummy_body(root, template)
            cli = [sys.executable, "-m", "instantdrive"]
            for mode, flags in (
                ("residual", []),
                ("joint", ["--smpl-adaptive", "--joint-confidence"]),
            ):
                with self.subTest(mode=mode):
                    out = folder / mode
                    subprocess.run(
                        [
                            *cli,
                            "train",
                            "--data",
                            str(root),
                            "--profile",
                            "compact",
                            "--steps",
                            "1600",
                            "--smpl-model",
                            str(template),
                            "--smpl-residual-knots",
                            "6",
                            "--verify",
                            "--layers",
                            "-o",
                            str(out),
                            *flags,
                        ],
                        check=True,
                    )
                    subprocess.run([*cli, "verify", str(out)], check=True)
                    self.assertTrue(json.loads((out / "verify.json").read_text())["passed"])
                    report = json.loads((out / "train.json").read_text())
                    self.assertEqual(report["updates_verified"], 1600)
                    self.assertEqual(report["finite_faults"], 0)
                    delta = report["smpl_residual"]
                    self.assertGreater(delta["updated_vertex_knots"], 0)
                    self.assertGreater(delta["max_m"], 0)
                    self.assertLessEqual(delta["max_m"], 0.18001)
                    if flags:
                        self.assertEqual(report["joint_gain"]["observations"], 7)
                        self.assertEqual(delta["body_ids"], [1])
                    else:
                        self.assertNotIn("joint_gain", report)
                        self.assertEqual(delta["knots"], 6)
                    reference = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
                    restored = compose_layers(out / "layers")
                    self.assertEqual(restored["format"], RESIDUAL_FORMAT)
                    validate(restored)
                    for k, v in reference["tensors"].items():
                        self.assertTrue(torch.equal(v, restored["tensors"][k]), k)
                    only = compose_layers(out / "layers", only=[1])
                    self.assertTrue(
                        torch.equal(only["tensors"]["body_residual"], restored["tensors"]["body_residual"])
                    )
