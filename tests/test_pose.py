"""CPU contract tests. No checkpoint, body template or dataset needed."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import joblib
import numpy as np
import torch

from instantdrive.body import make_smpl
from instantdrive.hmr2 import crop_grid, crops, rotation_matrices
from instantdrive.pose import PoseCollector
from instantdrive.preprocess import Box, Frame, Image, metadata
from instantdrive.waymo import actors


class FakeEstimator:
    device = torch.device("cpu")
    grid = crop_grid(device)

    def __init__(self):
        self.batches = []

    def __call__(self, x):
        self.batches.append(len(x))
        assert x.shape[1:] == (3, 256, 192)
        return torch.eye(3).repeat(len(x), 24, 1, 1), torch.ones(len(x), 10)


class PoseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frames = []
        for t in range(3):
            pose = np.eye(4)
            pose[:3, 3] = [-0.6 + t * 0.6, 0, 6]
            boxes = [
                Box("p", "Pedestrian", pose, [1, 2, 1], None),
                Box("r", "Cyclist", pose, [1, 2, 1], None),
            ]
            views = [
                Image(b"", (256, 192), np.array([f, f, 128, 96, 0, 0, 0, 0, 0]), np.eye(4), np.eye(4), t)
                for f in (128.0, 220.0)
            ]
            self.frames.append(Frame(np.eye(4), t, views, boxes, ()))
        moving, _ = metadata(SimpleNamespace(frames=self.frames, dataset="nuscenes"), self.root)
        self.collector = PoseCollector(self.root, self.frames, moving)
        self.model = self.root / "model"
        self.model.touch()

    def infer(self, times, batch=2):
        for t in range(3):
            for j in (0, 1):
                bits = np.full((96, 128), 8 if t in times else 4, np.uint8)
                self.collector.observe(t, j, bits)
                rgb = np.full((192, 256, 3), 128, np.uint8)
                cv2.imwrite(str(self.root / "images" / f"{t:03d}_{j}.jpg"), rgb)
        net = FakeEstimator()
        with ThreadPoolExecutor(2) as pool:
            report = self.collector.estimate(net, batch, pool, 2)
        self.assertEqual(report["measured_poses"], len(times))
        return net.batches, *actors(self.root, 3, np.eye(4), self.model)

    def test_multiview_and_gaps(self):
        batches, objects, human = self.infer([0, 2], 1)
        self.assertEqual(batches, [1, 1])
        self.assertEqual(objects[0]["node"], "SMPLNodes")
        self.assertEqual(objects[1]["node"], "DeformableNodes")
        self.assertEqual(list(human), [0])
        self.assertEqual(human[0]["selected_cam_idx"].tolist(), [1, -1, 1])
        self.assertEqual(human[0]["valid_mask"].tolist(), [True, False, True])
        self.assertEqual(human[0]["smpl"]["body_pose"].shape, (3, 23, 3, 3))
        obs = json.loads((self.root / "humanpose/observations.json").read_text())
        self.assertEqual(sum(o["selected"] for o in obs), 2)
        self.assertEqual(len(obs), 4)
        self.assertEqual(actors(self.root, 3, np.eye(4), None)[0][0]["node"], "DeformableNodes")
        cam = torch.eye(4).repeat(3, 1, 1)
        rotated = cam.clone()
        rotated[:, :2, :2] *= -1
        cameras = [SimpleNamespace(cam_to_worlds=x) for x in (cam, rotated)]
        with patch("instantdrive.body.rest_pose", return_value=(torch.zeros(1, 3), {})):
            make_smpl(objects, human, cameras, self.root, self.model)
        output = torch.load(self.root / "body.pt", weights_only=True)
        self.assertEqual(output["measured"][:, 0].tolist(), [True, False, True])
        torch.testing.assert_close(output["quats"][:, 0, 0, 3].abs(), torch.ones(3))

    def test_no_visible_people(self):
        batches, objects, _ = self.infer([])
        self.assertEqual(batches, [])
        self.assertEqual(joblib.load(self.root / "humanpose/smpl.pkl"), {})
        self.assertEqual(objects[0]["node"], "DeformableNodes")

    def test_single_measurement_falls_back(self):
        batches, objects, _ = self.infer([0])
        self.assertEqual(batches, [1])
        self.assertEqual(objects[0]["node"], "DeformableNodes")

    def test_crop_coordinates_and_rotations(self):
        rgb = torch.arange(256).reshape(1, 256, 1).expand(256, 256, 3)
        x = crops(rgb, torch.tensor([[128, 128, 256]]), crop_grid("cpu"))
        torch.testing.assert_close(x[0, 0, 128], torch.arange(32, 224).float())
        m = rotation_matrices(torch.tensor([[1, 0, 0, 1, 2, 0]]).repeat(2, 24))
        torch.testing.assert_close(m, torch.eye(3).expand(2, 24, 3, 3))
