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


def make_fixture(root, *, surround=False):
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
    camera_count = 6 if surround else 5
    sensor_poses = np.empty((frames, camera_count, 4, 4))
    lidar_count = 0
    wall = rng.uniform([23, -16, -9], [25, 16, 9], (15000, 3))
    for camera in range(camera_count):
        extrinsic = np.eye(4)
        extrinsic[1, 3] = (camera - 2) * 0.08
        if surround:
            from instantdrive.waymo import OPENCV_TO_WAYMO

            sensor_poses[:, camera] = extrinsic @ OPENCV_TO_WAYMO
            sensor_poses[:, camera, 0, 3] += np.arange(frames) * 0.01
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
        if surround:
            np.save(name.with_suffix(".npy"), lidar[:, 3:6])
            lidar_count += len(lidar)
        elif t % 2:
            name.with_suffix(".bin.gz").write_bytes(gzip.compress(lidar.tobytes()))
        else:
            lidar.tofile(name)
        for camera in range(camera_count):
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
    if surround:
        np.save(root / "camera_poses.npy", sensor_poses)
        meta = {
            "dataset": "nuscenes",
            "fps": 2,
            "lidar_format": "ego_xyz_f32",
            "frames": frames,
            "images": frames * camera_count,
            "lidar_points": lidar_count,
        }
        (root / "input_validation.json").write_text(json.dumps(meta))


@unittest.skipUnless(
    os.environ.get("INSTANTDRIVE_TEST_CUDA") == "1", "Set INSTANTDRIVE_TEST_CUDA=1 for the full CUDA test"
)
class GPUIntegration(unittest.TestCase):
    def test_high_ordinal_splat_receives_gradient(self):
        subprocess.run([sys.executable, str(Path(__file__).with_name("overflow_scene.py"))], check=True)

    def test_ply_expansion(self):
        from instantdrive import ply
        from instantdrive.build import load

        native = load().expand_ply
        n = 137
        rng = np.random.default_rng(313)

        def rand(k):
            return rng.normal(size=(n, k)).astype(np.float32)

        xyz, dc, alpha, scale, rotation = [rand(k) for k in (3, 3, 1, 3, 4)]
        codes = ply.pack(rand(45))
        blocks = codes.reshape(-1, ply.RECORD)
        # Include negative, zero and large shared exponents and the unused padding bytes.
        blocks[0, ply.VALUES : ply.VALUES + 8] = [-121, -72, 56, 91, 0, 1, -2, -30]
        basic = np.hstack((xyz, np.zeros_like(xyz), dc, ply.unpack(codes, 0, n), alpha, scale, rotation))
        for lo, hi in [(0, n), (0, 32), (29, 35), (31, 69), (31, 32), (17, 17), (130, n)]:
            out = native(xyz, dc, alpha, scale, rotation, codes, lo, hi)
            self.assertEqual(out.dtype, np.float32)
            self.assertEqual(out.tobytes(), basic[lo:hi].tobytes())
        for lo, hi in [(-1, 2), (33, 32), (1, n + 1)]:
            with self.assertRaises(ValueError):
                native(xyz, dc, alpha, scale, rotation, codes, lo, hi)
        with self.assertRaises(ValueError):
            native(xyz, dc, alpha, scale, rotation, codes[:-32], 0, n)

    def test_repeat_fit_from_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "007"
            out = Path(tmp) / "runs"
            cache = Path(tmp) / "decoded"
            make_fixture(root)
            cli = [
                sys.executable,
                "-m",
                "instantdrive",
                "train",
                "--data",
                str(root),
                "--input-cache",
                str(cache),
                "--profile",
                "compact",
                "--steps",
                "1600",
            ]
            for mode in ("created", "hit"):
                folder = out / mode
                subprocess.run([*cli, "--output", str(folder)], check=True)
                report = json.loads((folder / "train.json").read_text())
                self.assertEqual(report["input_cache"], mode)
                self.assertEqual(report["seed_cache"], mode)
                self.assertEqual(report["updates_verified"], 1600)

            def read_scene(name):
                meta = json.loads((out / name / "scene.json").read_text())
                return {
                    k: v for k, v in meta.items() if k not in ("preparation_seconds", "seed_selection_sec")
                }

            self.assertEqual(read_scene("created"), read_scene("hit"))
            self.assertEqual(len(list(cache.iterdir())), 1)

    def test_surround_cache_reload_and_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / "scene-0061"
            make_fixture(root, surround=True)
            cli = [sys.executable, "-m", "instantdrive"]
            for mode in ("created", "hit"):
                run = parent / mode
                subprocess.run(
                    [
                        *cli,
                        "train",
                        "--data",
                        str(parent),
                        "--scene",
                        root.name,
                        "--input-cache",
                        str(parent / "cache"),
                        "--profile",
                        "compact",
                        "--steps",
                        "1600",
                        "--verify",
                        "--layers",
                        "-o",
                        str(run),
                    ],
                    check=True,
                )
                report = json.loads((run / "train.json").read_text())
                self.assertEqual(report["input_cache"], mode)
                self.assertEqual(report["updates_verified"], 1600)
                self.assertEqual(report["camera_count"], 6)
                self.assertEqual(report["distinct_views"], 48)
                self.assertEqual(report["finite_faults"], 0)
                subprocess.run([*cli, "verify", str(run)], check=True)
                self.assertEqual(json.loads((run / "verify.json").read_text())["views"], 18)
            subprocess.run(
                [
                    *cli,
                    "render",
                    str(run / "layers"),
                    "--camera",
                    "5",
                    "--frames",
                    "0",
                    "7",
                    "--hide",
                    "0",
                    "--images",
                    "--no-video",
                    "-o",
                    str(parent / "rear"),
                ],
                check=True,
            )
            check = json.loads((parent / "rear/render.json").read_text())
            self.assertEqual(check["cameras"]["5"]["count"], 2)
            self.assertEqual(check["fps"], 2)
            self.assertEqual(check["cameras"]["5"]["width"], 480)

    def test_projection_and_depth_order(self):
        from instantdrive.build import load

        project = load().project_cloud
        # Two near points share a pixel. Keep both within 15 cm of the nearest,
        # reject the occluded point, right boundary and rear half-space.
        xyz = np.array([[0, 0, 2], [0, 0, 1.1], [0, 0, 1], [1, 1, 1], [2, 0, 1], [1, 0, -1]], np.float32)
        rgb = np.zeros_like(xyz, dtype=np.uint8)
        visible = np.zeros(len(xyz), bool)
        bits = np.zeros(len(xyz), np.uint8)
        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        sky = np.array([[1, 0], [0, 2]], np.uint8)
        depth = project(xyz, image, sky, rgb, visible, bits)
        np.testing.assert_equal(depth, [[1, 0], [0, 1]])
        np.testing.assert_equal(visible, [False, True, True, True, False, False])
        np.testing.assert_equal(rgb[visible], [image[0, 0], image[0, 0], image[1, 1]])
        np.testing.assert_equal(bits, [0, 1, 1, 2, 0, 0])
        project(xyz, image + 7, sky * 4, rgb, visible, bits)
        np.testing.assert_equal(bits, [0, 5, 5, 10, 0, 0])
        np.testing.assert_equal(rgb[3], image[1, 1] + 7)
        with self.assertRaises(ValueError):
            project(xyz, image, sky, rgb[:2], visible, bits)

    def test_support_and_ray_gather(self):
        from instantdrive.build import load
        from instantdrive.waymo import pack_rays

        gpu = load()
        raw = np.random.default_rng(77).normal(size=(79, 14)).astype(np.float32)
        raw[:6, 3] = [-2, 80, 79.99, -1.99, 81, 0]
        expected = raw[(raw[:, 3] > -2) & (raw[:, 3] < 80), 3:6]
        xyz, count = gpu.crop_lidar(raw)
        np.testing.assert_array_equal(xyz[:count], expected)
        self.assertRaises(ValueError, gpu.crop_lidar, raw[:, :13].copy())
        depth = np.zeros((9, 10), np.float32)
        depth[4, 4] = 5
        depth[4, 5] = 1
        depth[8, 9] = 81
        labels = np.zeros_like(depth, np.uint8)
        labels[3, 3] = 1
        labels[4, 4] = 6
        xyz = np.array([[20, 20, 5], [45, 45, 15], [-1, 0, 1]], np.float32)
        gpu.track_support(xyz, depth, labels, 1)
        self.assertEqual(labels[4, 4], 14)
        self.assertEqual(labels[3, 3], 1)
        self.assertEqual(labels[4, 5], 0)
        self.assertEqual(labels[5, 4], 8)
        self.assertEqual(labels[2, 2], 0)
        new = pack_rays(depth, labels, 24, 37, gpu.ray_indices)
        old = pack_rays(depth, labels, 24, 37)
        self.assertEqual(new[1:], (2, True))
        self.assertEqual(new[1:], old[1:])
        np.testing.assert_array_equal(new[0], old[0])
        self.assertRaises(ValueError, gpu.track_support, xyz, depth, labels[:2], 5)
        self.assertRaises(ValueError, gpu.ray_indices, depth[:3], labels)

    def test_mask_round_trip(self):
        from instantdrive.build import load

        pack = load().pack_masks
        rng = np.random.default_rng(201)
        cameras = [np.zeros((5, 9, 67), np.uint8) for _ in range(3)] + [
            np.ones((5, 7, 67), np.uint8) for _ in range(2)
        ]
        for i, cam in enumerate(cameras):
            cam[0, :, :] = i
            cam[-1, :, :] = rng.integers(0, 16, size=cam.shape[1:], dtype=np.uint8)
            cam[1, 3, 12:24] = 7
            cam[1, -1, -1] = 5
        maximum = 67 * 10
        encoded = pack(cameras, maximum)
        blocks = (maximum + 63) // 64
        table = encoded[: blocks * 25 * 4].view(np.int32)
        for j, cam in enumerate(cameras):
            for t, image in enumerate(cam):
                row = table[(5 * t + j) * blocks : (5 * t + j + 1) * blocks]
                values = []
                for code in row:
                    if code < 0:
                        values.extend([int(code) & 15] * 64)
                    else:
                        data = encoded[code : code + 32]
                        values.extend(np.stack([data & 15, data >> 4], axis=1).ravel().tolist())
                np.testing.assert_equal(values[: image.size], image.ravel())
        with self.assertRaises(ValueError):
            pack(cameras, 9)
        cameras[0][0, 0, 0] = 16
        with self.assertRaises(ValueError):
            pack(cameras, maximum)

    def test_native_full_training(self):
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
                    "fast960",
                    "--steps",
                    "2100",
                    "--verify",
                ],
                check=True,
            )
            subprocess.run([*cli, "verify", str(out)], check=True)
            report = json.loads((out / "train.json").read_text())
            stats = report["pixel_sampling"]
            self.assertEqual(report["distinct_views"], 40)
            self.assertEqual(report["updates_verified"], 2100)
            self.assertEqual(report["training_width"], 960)
            self.assertEqual(report["finite_faults"], 0)
            self.assertEqual(stats["warmup_views"], 0)
            self.assertEqual(stats["views_with_all_native_pixels"], 40)
            self.assertGreater(stats["min_visits_per_native_pixel"], 0)
            self.assertEqual(
                stats["full_views"],
                report["total_samples"],
            )
            self.assertTrue(json.loads((out / "verify.json").read_text())["passed"])

    def test_lossless_cuda_targets(self):
        import torch

        from instantdrive.engine import camera_upload

        gen = torch.Generator().manual_seed(4060)
        for n, h, w in ((1, 13, 32), (2, 443, 960), (3, 640, 960)):
            ramp = torch.arange(h * w).reshape(1, 1, h, w) // 4
            base = torch.randint(256, (n, 3, 1, 1), generator=gen)
            raw = (ramp + base).byte().cuda()
            pack = camera_upload.pack_rgb(raw)
            self.assertEqual(pack.dtype, torch.int32)
            self.assertLess(pack.nbytes, raw.nbytes)
            self.assertTrue(torch.equal(raw, camera_upload.unpack_rgb(pack, h, w)))
            raw.zero_()
            pack = camera_upload.pack_rgb(raw)
            self.assertTrue(torch.equal(raw, camera_upload.unpack_rgb(pack, h, w)))
        noisy = torch.randint(256, (2, 3, 17, 96), generator=gen, dtype=torch.uint8).cuda()
        self.assertEqual(camera_upload.pack_rgb(noisy).data_ptr(), noisy.data_ptr())
        odd = noisy[:, :, :, :63].contiguous()
        self.assertEqual(camera_upload.pack_rgb(odd).data_ptr(), odd.data_ptr())
        with self.assertRaises(RuntimeError):
            camera_upload.unpack_rgb(pack, 1280, 1920)

    def test_turbo_layers(self):
        import torch

        from instantdrive.layers import load_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "007"
            out = Path(tmp) / "model"
            scene = Path(tmp) / "recombined"
            make_fixture(root)
            cli = [sys.executable, "-m", "instantdrive"]
            subprocess.run(
                [
                    *cli,
                    "train",
                    "--data",
                    str(root),
                    "-o",
                    str(out),
                    "--profile",
                    "turbo960",
                    "--rgb-storage",
                    "packed",
                    "--steps",
                    "5200",
                    "--verify",
                ],
                env={**os.environ, "INSTANTDRIVE_VERIFY_BOUNDS": "1"},
                check=True,
            )
            subprocess.run([*cli, "verify", str(out)], check=True)
            subprocess.run(
                [*cli, "compose", str(out / "layers"), "-o", str(scene), "--frame", "7"], check=True
            )
            self.assertTrue((scene / "dynamic.ply").is_file())
            stats = json.loads((out / "train.json").read_text())
            self.assertEqual(stats["updates_verified"], 5200)
            self.assertEqual(stats["static_bounds"], 2)
            self.assertEqual(stats["group_false"], 0)
            self.assertEqual(stats["packed_frames"], 40)
            self.assertEqual(stats["checked_rgb_frames"], stats["packed_frames"])
            self.assertLess(stats["target_rgb_bytes"], stats["raw_rgb_bytes"])
            self.assertGreater(stats["direct_rgb_updates"], 0)
            self.assertEqual(stats["direct_rgb_updates"] + stats["spatial_loss_updates"], 5200)
            self.assertEqual(stats["distinct_views"], 40)
            self.assertEqual(stats["finite_faults"], 0)
            self.assertEqual(stats["pixel_sampling"]["warmup_views"], 0)
            self.assertEqual(stats["pixel_sampling"]["views_with_all_native_pixels"], 40)
            model = load_model(out)
            restored = load_model(scene)
            for key, v in model["tensors"].items():
                self.assertTrue(torch.equal(v, restored["tensors"][key]), key)
            if "temporal_rgb" in model["tensors"]:
                self.assertEqual(stats["appearance_optimizer_bytes"], 16 * stats["appearance_slots"])
                self.assertEqual(model["tensors"]["temporal_rgb"].dtype, torch.float32)
                self.assertGreater(model["tensors"]["temporal_rgb"].abs().sum().item(), 0.0)
            # Check the exact buffer used by the desktop editor, without Tk.
            from instantdrive.actor_brush import actor_range
            from instantdrive.editor import LiveScene
            from instantdrive.layers import compose_layers
            from instantdrive.static_edits import operation

            live = LiveScene(out / "layers")
            key = live.ids[0]
            start, end, _ = actor_range(live.model, key)
            change = dict(
                id=key, **operation([0, 0, 0], 100, rgb_delta=(0.3, -0.1, 0.1), max_scale_m=0.007)
            )
            self.assertEqual(live.edit_points(change), end - start)
            live.render(2, 0, "solo", key)
            live.render(2, 0, "source")
            self.assertTrue(torch.equal(live.renderer.params.dc.cpu(), model["tensors"]["dc"]))
            live.render(2, 0)
            saved = live.save(Path(tmp) / "edited", 2)
            reference = compose_layers(out / "layers", changes=saved / "changes.json")
            self.assertTrue(torch.equal(reference["tensors"]["dc"], live.renderer.params.dc.cpu()))
            self.assertTrue(torch.equal(reference["tensors"]["dc"], load_model(saved)["tensors"]["dc"]))
            self.assertTrue(
                torch.equal(reference["tensors"]["scaling"], live.renderer.params.scaling.cpu())
            )
            self.assertEqual(live.undo_brush(), change)
            self.assertTrue(torch.equal(model["tensors"]["scaling"], live.renderer.params.scaling.cpu()))
            self.assertEqual(live.edit_points(change), end - start)
            live.reset_track(key)
            self.assertFalse(live.brushes)
            self.assertTrue(torch.equal(live.renderer.params.dc.cpu(), model["tensors"]["dc"]))

            # One small JSON should carry the view, transforms, keyframes, and ordered brushes.
            from instantdrive.editor import Transform

            live.set(key, Transform((0.4, -0.3, 0.2), 4, False, ((1, 0, 0, 0, -5), (4, 0, 0.5, 0, 12))))
            other = live.ids[1]
            live.set(other, Transform(hidden=True))
            self.assertGreater(live.edit_points(change), 0)
            static = operation([0, 0, 0], 100, rgb_delta=(0.05, -0.1, 0.25))
            self.assertGreater(live.edit_points(static), 0)
            view = live.render(2, 1).clone()
            recipe = live.save_changes(Path(tmp) / "recipes", 2, 1, key)
            self.assertEqual(list(recipe.parent.iterdir()), [recipe])
            poses = live.poses.clone()
            live.reset()
            for _ in range(2):
                self.assertEqual(live.load_changes(recipe), (2, 1, key))
                self.assertTrue(torch.equal(view, live.render(2, 1)))
                self.assertTrue(torch.equal(poses, live.poses))
                self.assertFalse(live.visible[:, 1].any())
            bad = json.loads(recipe.read_text())
            bad["static"][0]["center_m"] = [50000] * 3
            with self.assertRaises(ValueError):
                live.load_changes(bad)
            self.assertTrue(torch.equal(view, live.render(2, 1)))
            self.assertEqual(live.undo_brush(), static)
            self.assertEqual(live.undo_brush(), change)
            self.assertEqual(live.load_changes({"scene": "007", "changes": []}), (None, None, None))
            self.assertFalse(live.edits)
            self.assertTrue(torch.equal(live.poses, model["tensors"]["poses"]))

    def test_limited_actor_scales(self):
        from instantdrive.layers import compose_layers

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "007"
            out = Path(tmp) / "bounded"
            make_fixture(root)
            limit = 0.022
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "instantdrive",
                    "train",
                    "--data",
                    str(root),
                    "-o",
                    str(out),
                    "--profile",
                    "turbo960",
                    "--max-actor-scale",
                    str(limit),
                    "--steps",
                    "1800",
                    "--verify",
                ],
                check=True,
            )
            stats = json.loads((out / "train.json").read_text())
            self.assertEqual(stats["actor_scale_override_m"], limit)
            self.assertEqual(stats["updates_verified"], 1800)
            self.assertLessEqual(stats["max_actor_scale_m"], limit + 1e-6)
            state = compose_layers(out / "layers")
            scales = state["tensors"]["scaling"].exp()
            start = state["offsets"][-1]
            self.assertAlmostEqual(float(scales[:start].max()), limit, places=6)
            self.assertGreater(float(scales[start:].max()), limit)

    def test_speed_priority_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "007"
            out = Path(tmp) / "speed"
            make_fixture(root)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "instantdrive",
                    "train",
                    "--data",
                    str(root),
                    "-o",
                    str(out),
                    "--profile",
                    "turbo960",
                    "--speed-priority",
                    "--steps",
                    "3200",
                    "--verify",
                ],
                check=True,
            )
            stats = json.loads((out / "train.json").read_text())
            settings = json.loads((out / "settings.json").read_text())
            self.assertTrue(settings["joint"]["speed_priority"])
            self.assertEqual(stats["updates_verified"], 3200)
            self.assertEqual(stats["training_width"], 960)
            self.assertEqual(stats["pixel_sampling"]["views_with_all_native_pixels"], 40)
            self.assertEqual(stats["direct_rgb_updates"] + stats["spatial_loss_updates"], 3200)
            self.assertEqual(stats["finite_faults"], 0)
            self.assertTrue((out / "layers" / "static.ply").is_file())
            self.assertTrue(json.loads((out / "layers" / "layers.json").read_text())["actors"])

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
                    "--detailed-metrics",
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
            scores = json.loads((out / "render" / "render.json").read_text())["original_view"]
            self.assertGreater(scores["static_psnr"], 0)
            self.assertIsNotNone(scores["ssim_y"])
            self.assertEqual(len((out / "render" / "frame_metrics.csv").read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
