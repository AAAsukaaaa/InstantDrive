"""Small raw-input regressions without sensor downloads or a GPU."""

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from instantdrive.nuscenes import category, pose, rows, scenes
from instantdrive.preprocess import Box, Image, regions, tracks
from instantdrive.raw_waymo import compensate, directions, records
from instantdrive.waymo import project_frame, resolve_scene


class RawInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_json_stream_boundary_and_truncation(self):
        f = self.root / "list.json"
        records = [{"token": "a", "value": "x" * (1 << 20)}, {"token": "b"}]
        f.write_text(json.dumps(records))
        self.assertEqual(list(rows(f)), records)
        f.write_text('[{"token":"foo"}')
        with self.assertRaises(ValueError):
            list(rows(f))

    def test_frame_convention_and_track_mask(self):
        rig = pose({"rotation": [1, 0, 0, 0], "translation": [10, 0, 0]})
        np.testing.assert_array_equal(rig[:3, :3], np.eye(3))
        self.assertEqual(category("vehicle.motorcycle"), "Cyclist")
        self.assertIsNone(category("movable_object.barrier"))
        view = Image(b"", (100, 80), np.array([60.0, 60, 50, 40, 0, 0, 0, 0, 0]), np.eye(4), rig, 0)
        actor = np.eye(4)
        actor[:3, 3] = [10, 0, 8]
        box = Box("abc", "Vehicle", actor, [4, 2, 1], None)
        later = actor.copy()
        later[0, 3] += 2
        moved = Box("abc", "Vehicle", later, [4, 2, 1], None)
        entries, moving = tracks([SimpleNamespace(boxes=[box]), SimpleNamespace(boxes=[moved])])
        self.assertEqual(entries[0]["frame_annotations"]["frame_idx"], [0, 1])
        self.assertEqual(moving, {"abc"})
        self.assertEqual(regions(view, [box], moving, view.size)[40, 50], 1)
        self.assertFalse(regions(view, [box], set(), view.size).any())
        actor[2, 3] = -3
        self.assertFalse(regions(view, [box], moving, view.size).any())

    def test_pushables_are_optional_and_keep_existing_instance_ids(self):
        name = "movable_object.pushable_pullable"
        self.assertIsNone(category(name))
        self.assertEqual(category(name, True), "Pushable")
        self.assertIsNone(category("movable_object.barrier", True))
        frames = []
        for t in range(2):
            world = np.eye(4)
            world[0, 3] = t
            vertical = np.eye(4)
            vertical[2, 3] = t
            frames.append(
                SimpleNamespace(
                    boxes=[
                        Box("push", "Pushable", world, [0.6, 0.5, 0.8], False),
                        Box("walker", "Pedestrian", world, [0.5, 0.5, 1.7], None),
                        Box("jitter", "Pushable", vertical, [0.5, 0.5, 0.9], False),
                    ]
                )
            )
        items, moving = tracks(frames)
        self.assertEqual(items[0]["id"], "walker")
        self.assertEqual(moving, {"push", "walker"})

    def test_range_image_and_deskew(self):
        sensor = SimpleNamespace(
            extrinsic=SimpleNamespace(transform=np.eye(4).ravel()), angles=[], low=-0.2, high=0.2
        )
        ray, _ = directions(sensor, 2, 3)
        self.assertGreater(ray[0, 1, 2], 0)
        self.assertLess(ray[1, 1, 2], 0)
        self.assertAlmostEqual(ray[0, 1, 1], 0.0)
        firing = torch.tensor([[[0.0, 0.0, np.pi / 2, 4.0, 5.0, 6.0]]])
        origin = torch.eye(4)
        origin[0, 3] = 4
        actual = compensate(torch.tensor([[[1.0, 0.0, 0.0]]]), firing, origin)
        torch.testing.assert_close(actual, torch.tensor([[[0.0, 6.0, 6.0]]]))

    @unittest.skipUnless(importlib.util.find_spec("google_crc32c"), "optional Waymo dependency")
    def test_crc_and_truncation(self):
        import google_crc32c

        def block(data):
            c = google_crc32c.value(data)
            return data + struct.pack("<I", (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF)

        f = self.root / "scene.tfrecord"
        data = block(struct.pack("<Q", 3)) + block(b"foo")
        f.write_bytes(data)
        self.assertEqual(list(records(f)), [b"foo"])
        for bad in (data[:6], data[:-1], data[:-5] + b"z" + data[-4:]):
            f.write_bytes(bad)
            with self.assertRaises(ValueError):
                list(records(f))

    def test_rear_points_and_pose_at_exposure(self):
        root = self.root / "scene-0061"
        for name in ("intrinsics", "extrinsics", "images", "lidar", "ego_pose", "sky_masks", "instances"):
            (root / name).mkdir(parents=True)
        (root / "instances/instances_info.json").write_text("{}")
        self.assertEqual(resolve_scene(self.root, root.name), root)
        with self.assertRaises(ValueError):
            resolve_scene(self.root, "../scene-0061")
        np.save(root / "lidar/000.npy", np.array([[-5, 0, 0], [-120, 0, 0]], np.float32))
        view = torch.eye(4)
        view[:3, :3] = torch.tensor([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
        cam = SimpleNamespace(
            k=np.eye(3, dtype=np.float32),
            cam_to_worlds=view[None],
            WIDTH=1,
            HEIGHT=1,
            depth=np.empty((1, 1, 1), np.float32),
            rgb=np.ones((1, 1, 1, 3), np.uint8),
            mask_bits=np.zeros((1, 1, 1), np.uint8),
        )
        for surround, expected in [(True, [2, 1, 1]), (False, [2, 0, 0])]:
            out = project_frame(root, 0, np.eye(4), [cam], {}, 0, compact=True, surround=surround)
            self.assertEqual(out[3], expected)

    def test_keyframes_with_asynchronous_poses(self):
        from instantdrive.nuscenes import CAMERAS

        dest = self.root / "v1.0-mini"
        dest.mkdir()
        base = {"rotation": [1, 0, 0, 0], "translation": [0, 0, 0]}

        def table(key, values):
            (dest / (key + ".json")).write_text(json.dumps(values))

        table(
            "scene",
            [
                {
                    "name": "scene-0061",
                    "token": "s",
                    "first_sample_token": "a",
                    "last_sample_token": "a",
                    "nbr_samples": 1,
                }
            ],
        )
        table("sample", [{"token": "a", "scene_token": "s", "next": ""}])
        table("category", [{"token": "car", "name": "vehicle.car"}])
        table("instance", [{"token": "i", "category_token": "car"}])
        table("sample_annotation", [dict(sample_token="a", instance_token="i", size=[2, 4, 1], **base)])
        table(
            "ego_pose",
            [dict(token="l", **base), {"token": "c", "rotation": [1, 0, 0, 0], "translation": [1, 0, 0]}],
        )
        channels = (*CAMERAS, "LIDAR_TOP")
        table("sensor", [{"token": k, "channel": k} for k in channels])
        table(
            "calibrated_sensor",
            [dict(token=k, sensor_token=k, camera_intrinsic=np.eye(3).tolist(), **base) for k in channels],
        )
        samples = []
        for k in channels:
            (self.root / k).touch()
            samples.append(
                {
                    "filename": k,
                    "sample_token": "a",
                    "is_key_frame": True,
                    "calibrated_sensor_token": k,
                    "ego_pose_token": "c" if k in CAMERAS else "l",
                    "width": 1600,
                    "height": 900,
                    "timestamp": 0,
                }
            )
        table("sample_data", samples + [dict(samples[0], is_key_frame=False)])
        frame = next(scenes(self.root, dest.name, "scene-0061")).frames[0]
        self.assertEqual(len(frame.views), 6)
        self.assertEqual(frame.views[5].pose[0, 3] - frame.ego[0, 3], 1)
        self.assertEqual(frame.boxes[0].size, [4, 2, 1])
        table("sample_data", samples[1:])
        with self.assertRaisesRegex(ValueError, "CAM_FRONT"):
            next(scenes(self.root, dest.name, "scene-0061"))
