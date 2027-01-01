"""Round-trip and edit 3DGS scenes without a CUDA build or dataset."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from instantdrive import ply
from instantdrive.checkpoint import FORMAT, RESIDUAL_FORMAT, validate, write_json
from instantdrive.layer_motion import local_positions, world_layer
from instantdrive.layers import (
    compose_layers,
    export_layers,
    export_motion,
    original_visibility,
    save_composition,
)


def scene(camera_count=5):
    n, frames, objects, knots = 93, 4, 2, 3
    rng = np.random.default_rng(7349)

    def values(*shape):
        return torch.from_numpy((rng.standard_normal(shape) * 0.1).astype(np.float32))

    t = {
        "xyz": values(n, 3),
        "dc": values(n, 1, 3),
        "scaling": values(n, 3),
        "rotation": torch.eye(4)[0].repeat(n, 1),
        "opacity": values(n, 1),
        "sh_rest": torch.from_numpy(ply.pack(values(n, 45).numpy())),
        "view": torch.eye(4).repeat(camera_count * frames, 1, 1),
        "center": values(camera_count * frames, 3),
        "reference": torch.eye(4).repeat(camera_count * frames, 1, 1),
        "k": values(camera_count * frames, 8),
        "affine": values(camera_count * frames, 12),
        "sky": values(6, 4, 4, 3),
        "poses": torch.eye(4).repeat(frames, objects, 1, 1),
        "valid": torch.tensor([[True, False], [True, True], [False, True], [True, True]]),
        "inv_height": torch.ones(objects),
        "field": values(1, 3, knots, 3, 3),
        "joints": torch.empty(0, 6890, 4, dtype=torch.int32),
        "binding": torch.empty(0, 6890, 4, 4),
        "bones": torch.empty(frames, 0, 24, 3, 4),
        "temporal_rgb": values(5, 54, 3),
    }
    t["view"][:, 2, 3] = torch.arange(camera_count * frames)
    t["poses"][:, 0, 0, 3] = torch.arange(frames)
    t["xyz"][17] = 0
    state = {
        "format": FORMAT,
        "scene": "007",
        "frames": frames,
        "cameras": [{"id": i, "width": 512, "height": 317} for i in range(camera_count)],
        "sh_degree": 3,
        "extent": 18.0,
        "compact_box_mult": 0.68,
        "offsets": [0, 17, 54],
        "tracks": [
            {"id": 12, "kind": "Vehicle", "node": "RigidNodes", "points": 17, "active_frames": 3},
            {"id": 2, "kind": "Pedestrian", "node": "DeformableNodes", "points": 37, "active_frames": 3},
        ],
        "dimensions": [2, 1, 1, 0, 17, 2, knots, 3],
        "tensors": t,
    }
    validate(state)
    return state


class ResidualLayers(unittest.TestCase):
    @staticmethod
    def fixture():
        model = scene(6)
        t = model["tensors"]
        n = 17 + 6890 + 39
        for key in ["xyz", "dc", "scaling", "rotation", "opacity"]:
            t[key] = t[key][:1].expand(n, *t[key].shape[1:]).clone()
        t["sh_rest"] = torch.from_numpy(ply.pack(np.zeros((n, 45), np.float32)))
        del t["temporal_rgb"]
        t["field"] = t["field"][:0]
        t["bones"] = torch.eye(4)[:3].repeat(4, 1, 24, 1, 1)
        t["bones"][:, 0, 0, 0, 3] = 0.25
        t["joints"] = torch.zeros(1, 6890, 4, dtype=torch.int32)
        t["binding"] = torch.zeros(1, 6890, 4, 4)
        t["binding"][0, :, 0, 3] = 1
        t["body_residual"] = torch.zeros(2, 1, 6890, 3)
        t["body_residual"][1, 0, 0, 0] = 0.15
        model["format"] = RESIDUAL_FORMAT
        model["offsets"][-1] = 17 + 6890
        model["dimensions"] = [2, 1, 0, 1, 17, 55, 3, 3]
        model["tracks"][1].update(node="SMPLNodes", points=6890)
        validate(model)
        return model

    def test_residual_and_trajectory_round_trip(self):
        model = self.fixture()
        for frame in range(4):
            local = local_positions(model, 1, frame)
            self.assertAlmostEqual(local[0, 0], 0.25 + 0.05 * frame, places=6)
            self.assertAlmostEqual(local[1, 0], 0.25, places=6)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "layers"
            export_layers(model, root, 2)
            moved = compose_layers(root, yaw=[(2, 90)])
            self.assertTrue(
                torch.equal(moved["tensors"]["body_residual"], model["tensors"]["body_residual"])
            )
            np.testing.assert_allclose(world_layer(moved, 1, 3)[0, :3], [0, 0.4, 0], atol=1e-6)

    def test_missing_and_malformed_residual(self):
        with self.assertRaises(ValueError):
            validate({"format": RESIDUAL_FORMAT})
        model = self.fixture()
        model["tensors"]["body_residual"] = torch.zeros(2, 1, 6891, 3)
        with self.assertRaises(ValueError):
            validate(model)
        del model["tensors"]["body_residual"]
        with self.assertRaises(ValueError):
            validate(model)
        model["format"] = FORMAT
        validate(model)
        self.assertAlmostEqual(local_positions(model, 1, 3)[0, 0], 0.25)


class SurroundLayers(unittest.TestCase):
    def test_rear_camera_roundtrip(self):
        from instantdrive.track_index import best_view

        state = scene(6)
        state.update(scene="scene-0061", dataset="nuscenes", fps=2.0)
        state["cameras"][5]["K"] = [[100, 0, 256], [0, 100, 159], [0, 0, 1]]
        poses = state["tensors"]["poses"][:, 0]
        poses[:, 2, 3] = 8
        visible = state["tensors"]["valid"][:, 0]
        chosen = best_view(state, poses, visible)
        self.assertEqual(chosen[1], 5)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            export_layers(state, root / "layers")
            restored = compose_layers(root / "layers")
            self.assertEqual(restored["tensors"]["view"].shape, (24, 4, 4))
            self.assertTrue(torch.equal(state["tensors"]["center"], restored["tensors"]["center"]))
            self.assertEqual(restored["dataset"], "nuscenes")
            manifest = json.loads((root / "layers" / "layers.json").read_text())
            sequence = export_motion(root / "layers", root / "sequence", [1, 3])
            for index in (manifest, sequence):
                self.assertEqual(index["fps"], 2)
                self.assertEqual(index["camera_count"], 6)

    def test_bad_camera_count_and_invalid_fps(self):
        state = scene(6)
        state["fps"] = float("nan")
        with self.assertRaises(ValueError):
            validate(state)
        state.pop("fps")
        state["cameras"].append({"id": 6, "width": 512, "height": 317})
        with self.assertRaises(ValueError):
            validate(state)


class Layers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.layers = self.root / "layers"
        self.original = scene()
        torch.save(self.original, self.root / "model.pt")
        export_layers(self.root, self.layers, 3)
        # The exported folder must not depend on a source checkpoint or data path.
        (self.root / "model.pt").unlink()
        self.manifest = self.layers / "layers.json"
        self.info = json.loads(self.manifest.read_text(encoding="utf8"))

    def test_motion_cache_matches_rotations_and_skips_singletons(self):
        from scipy.spatial.transform import Rotation

        from instantdrive.layer_motion import motion_cache

        state = scene()
        t = state["tensors"]
        rng = np.random.default_rng(703)
        poses = Rotation.random(4, random_state=rng)
        t["poses"][:, 0, :3, :3] = torch.from_numpy(poses.as_matrix())
        local = rng.normal(size=(17, 4)).astype(np.float32)
        t["rotation"][:17] = torch.from_numpy(local)
        cache = motion_cache(state, [0, 1])
        self.assertEqual(list(cache), [0])
        self.assertFalse(motion_cache(state, [0, 1], max_bytes=1))
        baseline = cache[0][0].copy()
        for f in (1, 0, 3, 1):
            expected = Rotation.from_matrix(t["poses"][f, 0, :3, :3].numpy()) * Rotation.from_quat(
                local[:, [1, 2, 3, 0]]
            )
            actual = world_layer(state, 0, f, cache)
            np.testing.assert_allclose(
                actual[:, 58:62], expected.as_quat()[:, [3, 0, 1, 2]], rtol=1e-6, atol=1e-7
            )
            np.testing.assert_array_equal(actual, world_layer(state, 0, f))
        np.testing.assert_array_equal(cache[0][0], baseline)

    def test_world_motion_export(self):
        out = self.root / "motion"
        index = export_motion(self.layers, out)
        self.assertEqual(json.loads((out / "sequence.json").read_text("utf8")), index)
        self.assertEqual([f["points"] for f in index["frames"]], [17, 54, 37, 54])
        self.assertEqual(index["frames"][1]["tracks"][1], {"id": 2, "begin": 17, "end": 54})
        self.assertEqual([t["id"] for t in index["tracks"]], [12, 2])
        np.testing.assert_array_equal(ply.read_ply(out / "002.ply"), world_layer(self.original, 1, 2))
        self.assertEqual((out / "003.ply").read_bytes(), (self.layers / "dynamic.ply").read_bytes())
        with self.assertRaises(FileExistsError):
            export_motion(self.layers, out)

    def test_world_motion_selection(self):
        out = self.root / "selected"
        for frames in ([0, 0], [-1], [4], [], [False]):
            with self.assertRaises(ValueError):
                export_motion(self.layers, out, frames)
            self.assertFalse(out.exists())
        index = export_motion(self.layers, out, [2, 1], only=[12], move=[(12, 2, -1, 0)])
        self.assertEqual([f["frame"] for f in index["frames"]], [1, 2])
        self.assertEqual([t["id"] for t in index["tracks"]], [12])
        expected = world_layer(self.original, 0, 1)
        expected[:, :3] += (2, -1, 0)
        np.testing.assert_allclose(ply.read_ply(out / "001.ply"), expected, atol=1e-6)
        self.assertEqual(len(ply.read_ply(out / "002.ply")), 0)
        self.assertFalse((out / "000.ply").exists())

    def test_actor_index_is_optional_and_keeps_gaps(self):
        from instantdrive.track_index import best_view, frame_ranges

        path = self.layers / self.info["actor_index"]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            entries = list(csv.DictReader(stream))
        self.assertEqual([a["id"] for a in entries], ["12", "2"])
        self.assertEqual(entries[0]["frame_ranges"], "0..1 3..3")
        self.assertEqual(entries[1]["frame_ranges"], "1..3")
        self.assertEqual(entries[1]["deformation"], "actors/00002.npz")
        self.assertEqual(entries[0]["preview_camera"], "")
        self.assertEqual(frame_ranges([False, False]), "")
        state = self.original
        for c in state["cameras"]:
            c["K"] = [[90, 0, 256], [0, 90, 158], [0, 0, 1]]
        poses = torch.eye(4).repeat(4, 1, 1)
        poses[:, 2, 3] = torch.tensor([14.0, 8.0, 2.0, 10.0])
        pick = best_view(state, poses, state["tensors"]["valid"][:, 0])
        self.assertEqual(pick[0], 1)
        path.unlink()
        self.assertTrue(torch.equal(compose_layers(self.layers)["tensors"]["xyz"], state["tensors"]["xyz"]))

    def test_independent_roundtrip(self):
        out = compose_layers(self.manifest)
        self.assertEqual(set(self.original["tensors"]), set(out["tensors"]))
        for k, x in self.original["tensors"].items():
            self.assertTrue(torch.equal(x, out["tensors"][k]), k)
        self.assertEqual(len(ply.read_ply(self.layers / "static.ply")), 39)
        snap = ply.read_ply(self.layers / "dynamic.ply")
        self.assertEqual(len(snap), 54)
        self.assertEqual(self.info["snapshot"]["frame"], 3)
        np.testing.assert_array_equal(snap[17:], world_layer(out, 1, 3))
        save_composition(out, self.root / "new")
        with self.assertRaises(FileExistsError):
            export_layers(self.root / "new", self.layers)

    def test_motion_and_color_at_last_frame(self):
        t = self.original["tensors"]
        world = world_layer(self.original, 0, 3)
        np.testing.assert_allclose(world[:, :3], t["xyz"][:17].numpy() + [3.0, 0, 0], atol=1e-6)
        expected = t["dc"][:17, 0].numpy() + t["temporal_rgb"][-1, :17].numpy() / np.float32(
            0.28209479177387814
        )
        np.testing.assert_allclose(world[:, 6:9], expected, atol=1e-6)
        for f, k in [(0, 0), (3, 2)]:
            p = local_positions(self.original, 1, f)
            np.testing.assert_allclose(p[0], t["field"][0, :, k, 1].sum(0), atol=1e-6)

    def test_edit_and_restore(self):
        out = compose_layers(self.layers, hide=[2], move=[(12, 1, 2, 3)], yaw=[(12, 90)])
        poses = out["tensors"]["poses"]
        np.testing.assert_allclose(poses[0, 0, :3, 3], [1, 2, 3])
        np.testing.assert_allclose(poses[0, 0, :3, 0], [0, 1, 0], atol=1e-6)
        self.assertTrue(torch.equal(poses[:, 1], self.original["tensors"]["poses"][:, 1]))
        self.assertTrue(torch.equal(out["tensors"]["appearance_poses"], self.original["tensors"]["poses"]))
        self.assertFalse(out["tensors"]["valid"][:, 1].any())
        self.assertTrue(torch.equal(original_visibility(out), self.original["tensors"]["valid"]))
        save_composition(out, self.root / "edited", 0)
        export_layers(self.root / "edited", self.root / "saved")
        saved = self.root / "saved" / "layers.json"
        info = json.loads(saved.read_text())
        info["actors"][1]["enabled"] = True
        write_json(saved, info)
        restored = compose_layers(saved)
        self.assertTrue(torch.equal(restored["tensors"]["valid"], self.original["tensors"]["valid"]))
        self.assertTrue(torch.equal(restored["tensors"]["poses"], poses))
        self.assertNotIn("hidden_tracks", restored)
        self.assertTrue(
            torch.equal(restored["tensors"]["appearance_poses"], self.original["tensors"]["poses"])
        )

    def test_filters_and_trajectory(self):
        row = self.info["actors"][1]
        path = self.layers / row["trajectory"]
        frames = json.loads(path.read_text())
        frames[1]["visible"] = False
        frames[2]["object_to_world"][1][3] = 1.25
        write_json(path, frames)
        solo = compose_layers(self.layers, only=[2])
        self.assertEqual(len(solo["tensors"]["xyz"]), 54)
        self.assertFalse(solo["tensors"]["sky"].any())
        self.assertFalse(solo["tensors"]["valid"][:, 0].any())
        self.assertFalse(solo["tensors"]["valid"][1, 1])
        self.assertEqual(solo["tensors"]["poses"][2, 1, 1, 3], 1.25)
        self.assertFalse(compose_layers(self.layers, static_only=True)["tensors"]["valid"].any())
        with self.assertRaises(ValueError):
            compose_layers(self.layers, only=[2], hide=[2])
        with self.assertRaises(ValueError):
            compose_layers(self.layers, move=[(555, 0, 0, 0)])

    def test_edit_ply_and_remove_actor_points(self):
        path = self.layers / "actors" / "00012.ply"
        v = ply.read_ply(path)
        v[1, 6] = -0.826
        v[2, 9] = 0.421
        path.unlink()
        ply.write_ply(path, len(v) - 1, [v[1:]])
        state = compose_layers(self.layers)
        t = state["tensors"]
        self.assertEqual(state["offsets"], [0, 16, 53])
        self.assertEqual(state["dimensions"][4], 16)
        self.assertTrue(torch.equal(t["temporal_rgb"], self.original["tensors"]["temporal_rgb"][:, 1:]))
        self.assertAlmostEqual(t["dc"][0, 0, 0].item(), -0.826, places=6)
        self.assertAlmostEqual(ply.unpack(t["sh_rest"].numpy(), 1, 2)[0, 0], 0.421, delta=0.004)
        self.assertTrue(torch.equal(t["xyz"], self.original["tensors"]["xyz"][1:]))

    def test_static_brush_and_replay(self):
        from instantdrive.static_edits import SH_C0, operation

        # A large first brush overlaps every actor. The offset must keep them immutable.
        changes = {
            "scene": "007",
            "static": [
                operation([0, 0, 0], 2, (0, 3, 0), (0.06, -0.2, 0.1)),
                operation([0, 3, 0], 2, hidden=True),
            ],
        }
        path = self.root / "paint.json"
        write_json(path, changes)
        source = self.original["tensors"]
        t = compose_layers(self.layers, static_edits=path)["tensors"]
        for k in ("xyz", "dc", "opacity", "rotation", "scaling"):
            self.assertTrue(torch.equal(t[k][:54], source[k][:54]), k)
        self.assertTrue(torch.equal(t["sh_rest"], source["sh_rest"]))
        torch.testing.assert_close(t["xyz"][54:], source["xyz"][54:] + torch.tensor([0, 3, 0]))
        torch.testing.assert_close(
            t["dc"][54:], source["dc"][54:] + torch.tensor([0.06, -0.2, 0.1]) / SH_C0
        )
        self.assertTrue((t["opacity"][54:] == -24.0).all())
        pristine = compose_layers(self.layers)["tensors"]
        self.assertTrue(torch.equal(pristine["xyz"], source["xyz"]))
        with self.assertRaises(ValueError):
            compose_layers(self.layers, dynamic_only=True, static_edits=path)
        for invalid in (
            {"scene": "001", "static": []},
            [operation([8, 9, 10], 0.001)],
            [{"center_m": [0, 0, 0], "radius_m": float("nan")}],
            [{"center_m": [0, 0, 0], "radius_m": 1, "hidden": "no"}],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compose_layers(self.layers, static_edits=invalid)

    def test_heading_matches_original_view(self):
        from instantdrive.editor import Transform, match_view_yaw

        view = [1, 4, 0]
        origin = [9, 4, 1]
        shifted = [9, -4, 2]
        initial = Transform((0, -8, 1), 11, False, ((0, 0, 0, 0, 20), (2, 0, 0, 0, 40)))
        edit = match_view_yaw(initial, view, origin, shifted, 1, 3)
        self.assertAlmostEqual(edit.yaw, -75)
        self.assertEqual(edit.offset, initial.offset)
        self.assertEqual(edit.keys, initial.keys)
        key = match_view_yaw(initial, view, origin, shifted, 1, 3, keyframe=True)
        self.assertEqual(key.yaw, initial.yaw)
        self.assertEqual(key.keys[1], (1, 0, 0, 0, -56))
        self.assertEqual(key.keys[::2], initial.keys)
        self.assertAlmostEqual(match_view_yaw(Transform(), view, shifted, origin, 1, 3).yaw, 45)
        self.assertAlmostEqual(match_view_yaw(Transform(), view, origin, origin, 1, 3).yaw, 0)
        with self.assertRaises(ValueError):
            match_view_yaw(Transform(), view, view, origin, 1, 3)

    def test_saved_changes_view_and_brush_order(self):
        from instantdrive.layers import read_changes
        from instantdrive.static_edits import operation

        first = dict(id=12, **operation((0, 0, 0), 1, hidden=True))
        second = operation((0, 0, 0), 2, rgb_delta=(0.1, 0.2, 0.3))
        doc = {
            "scene": "007",
            "frame": 3,
            "camera": 4,
            "selected": 12,
            "static": [second],
            "actor_brushes": [first],
            "brush_order": "as",
            "changes": [
                {
                    "id": 12,
                    "translation_m": [2, 0, -1],
                    "yaw_deg": 4,
                    "hidden": False,
                    "keyframes": [[0, 0, 0, 0, 0], [3, 1, 0, -1, 9]],
                }
            ],
        }
        path = self.root / "changes.json"
        write_json(path, doc)
        transforms, brushes, view = read_changes(self.original, path)
        self.assertEqual(view, (3, 4, 12))
        self.assertEqual(transforms[12].offset, (2, 0, -1))
        self.assertEqual(transforms[12].keys[-1], (3, 1, 0, -1, 9))
        self.assertEqual(brushes, [first, second])
        orig = compose_layers(self.layers, changes=doc)["tensors"]
        for k in ("frame", "camera", "selected", "brush_order"):
            del doc[k]
        legacy = compose_layers(self.layers, changes=doc)["tensors"]
        for name, value in orig.items():
            self.assertTrue(torch.equal(legacy[name], value), name)

    def test_reject_ambiguous_edit_log(self):
        from instantdrive.layers import read_changes

        doc = {"scene": "007", "changes": []}
        for key, value in (
            ("camera", 5),
            ("frame", 4),
            ("selected", 9),
            ("selected", True),
            ("static", [{"id": 12}]),
            ("brush_order", "as"),
            ("actor_brushes", [{}]),
            ("changes", [{}]),
            ("scene", "066"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_changes(self.original, dict(doc, **{key: value}))

    def test_combined_changes(self):
        from instantdrive.static_edits import operation

        doc = {
            "scene": "007",
            "static": [operation((0, 0, 0), 1, hidden=True)],
            "changes": [
                {"id": 12, "translation_m": [2, -1, 0], "yaw_deg": 15, "hidden": False},
                {"id": 2, "translation_m": [0, 0, 0], "yaw_deg": 0, "hidden": True},
            ],
        }
        path = self.root / "changes.json"
        write_json(path, doc)
        replay = compose_layers(self.layers, changes=path)
        control = compose_layers(
            self.layers, hide=[2], move=[(12, 2, -1, 0)], yaw=[(12, 15)], static_edits=doc
        )
        for key, value in control["tensors"].items():
            self.assertTrue(torch.equal(replay["tensors"][key], value), key)
        with self.assertRaises(ValueError):
            compose_layers(self.layers, changes=path, move=[(12, 1, 0, 0)])
        doc["changes"][0]["id"] = 2
        with self.assertRaises(ValueError):
            compose_layers(self.layers, changes=doc)

    def test_keyframes_and_track_gaps(self):
        from instantdrive.layers import motion_curve

        keys = [[0, 0.0, 0.0, 0.0, 170.0], [2, 2.0, -2.0, 0.0, -170.0]]
        curve = motion_curve(keys, 4)
        np.testing.assert_allclose(curve[1], [1.0, -1.0, 0.0, -180.0])
        np.testing.assert_allclose(curve[-1], keys[1][1:])
        edit = {"id": 12, "hidden": False, "translation_m": [2, 0, 0], "yaw_deg": 0, "keyframes": keys}
        doc = {"scene": "007", "static": [], "changes": [edit]}
        after = compose_layers(self.layers, changes=doc)["tensors"]
        np.testing.assert_allclose(after["poses"][:, 0, 0, 3], [2.0, 4.0, 2.0, 7.0])
        np.testing.assert_allclose(after["poses"][:, 0, 1, 3], [0.0, -1.0, 0.0, -2.0])
        self.assertFalse(after["valid"][2, 0])
        self.assertAlmostEqual(float(after["poses"][1, 0, 0, 0]), -1.0)
        self.assertEqual(keys[1][-1], -170.0)
        for bad in [
            keys[::-1],
            keys + keys,
            [[-1, 0, 0, 0, 0]],
            [[4, 0, 0, 0, 0]],
            [[1.5, 0, 0, 0, 0]],
            [[1, 0, 0, 0, np.nan]],
        ]:
            with self.subTest(keys=bad), self.assertRaises(ValueError):
                motion_curve(bad, 4)

    def test_road_copy(self):
        from instantdrive.road import _append, _intersect, _plane, _surface

        x, y = np.mgrid[-9:9:0.5, -9:9:0.5]
        xyz = np.stack((x, y, 0.02 * x - 0.014 * y), axis=-1).reshape(-1, 3)
        center = np.asarray([0.0, 0.0, 1.8])
        plane = _plane(xyz, center, np.asarray([4, 0, 0]), 0.05)
        np.testing.assert_allclose(plane, [0.02, -0.014, 0.0], atol=1.0e-6)
        trace = _intersect(
            center,
            np.array([[110, 0, 10], [0, 110, 7], [0, 0, 1]]),
            np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]),
            plane,
        )
        y, x = np.mgrid[:36, :27]
        pts, d = trace(x, y)
        keep = (d > 4) & (d < 18)
        np.testing.assert_allclose(pts[keep, 2], pts[keep, 0] * 0.02 - pts[keep, 1] * 0.014, atol=1e-6)
        patch = _surface(trace, keep, np.ones((*keep.shape, 3)) * 0.28, np.zeros(12), d)
        self.assertGreater(len(patch), 64)
        drop = np.zeros(39, dtype=bool)
        drop[:5] = True
        result = _append(self.original, drop, patch)
        t = result["tensors"]
        self.assertTrue(torch.equal(t["xyz"][:93], self.original["tensors"]["xyz"]))
        self.assertTrue(torch.equal(t["opacity"][:54], self.original["tensors"]["opacity"][:54]))
        self.assertTrue((t["opacity"][54:59] == -24.0).all())
        self.assertEqual(len(t["xyz"]), len(patch) + 93)
        rest = ply.unpack(t["sh_rest"].numpy(), 0, len(t["xyz"]))
        np.testing.assert_array_equal(
            rest[:93], ply.unpack(self.original["tensors"]["sh_rest"].numpy(), 0, 93)
        )
        self.assertFalse(rest[93:].any())
        save_composition(result, self.root / "testroad")
        export_layers(self.root / "testroad", self.root / "roadlayers")
        rebuilt = compose_layers(self.root / "roadlayers")
        for k, v in t.items():
            self.assertTrue(torch.equal(v, rebuilt["tensors"][k]), k)

    def test_actor_brush_is_local(self):
        from instantdrive.static_edits import SH_C0, operation

        original = self.original["tensors"]
        doc = {
            "scene": self.original["scene"],
            "changes": [],
            "static": [],
            "actor_brushes": [
                dict(id=12, **operation([0, 0, 0], 100, (0.0, 1.0, 2.0), (0.2, 0, 0))),
                dict(id=2, **operation([0, 0, 0], 100, hidden=True)),
            ],
        }
        changed = compose_layers(self.layers, changes=doc)
        t = changed["tensors"]
        self.assertTrue(torch.equal(t["xyz"][17:], original["xyz"][17:]))
        self.assertTrue(torch.equal(t["dc"][17:], original["dc"][17:]))
        self.assertTrue(torch.equal(t["opacity"][:17], original["opacity"][:17]))
        self.assertTrue(torch.equal(t["opacity"][54:], original["opacity"][54:]))
        self.assertTrue((t["opacity"][17:54] == -24).all())
        torch.testing.assert_close(t["dc"][:17, 0, 0], original["dc"][:17, 0, 0] + 0.2 / SH_C0)
        torch.testing.assert_close(t["xyz"][:17], original["xyz"][:17] + torch.tensor([0.0, 1.0, 2.0]))
        self.assertTrue(torch.equal(t["poses"], original["poses"]))
        self.assertTrue(torch.equal(t["sh_rest"], original["sh_rest"]))
        save_composition(changed, self.root / "local")
        export_layers(self.root / "local", self.root / "local_layers")
        copy = compose_layers(self.root / "local_layers")
        for name, value in t.items():
            self.assertTrue(torch.equal(value, copy["tensors"][name]), name)
        doc["actor_brushes"][0]["id"] = 999
        with self.assertRaisesRegex(ValueError, "known integer actor"):
            compose_layers(self.layers, changes=doc)
        doc["actor_brushes"] = [dict(id=2, **operation([99, 98, 97], 0.001))]
        with self.assertRaisesRegex(ValueError, "No Gaussian"):
            compose_layers(self.layers, changes=doc)

    def test_limit_oversized_splats(self):
        from instantdrive.static_edits import operation

        src = self.original["tensors"]
        edit = operation([0, 0, 0], 10, max_scale_m=0.18)
        result = compose_layers(
            self.layers,
            changes={
                "changes": [],
                "scene": self.original["scene"],
                "actor_brushes": [dict(id=12, **edit)],
                "static": [operation([0, 0, 0], 10, max_scale_m=0.93)],
            },
        )
        dst = result["tensors"]
        ref = src["scaling"].clone()
        ref[:17].clamp_max_(float(np.log(0.18)))
        ref[54:].clamp_max_(float(np.log(0.93)))
        self.assertTrue(torch.equal(dst["scaling"], ref))
        for name, value in src.items():
            if name != "scaling":
                self.assertTrue(torch.equal(dst[name], value), name)
        self.assertNotIn("max_scale_m", operation([1, 1, 1], 2))
        for val in [-1.0, float("nan"), float("inf"), True, 1.0e-20]:
            with self.assertRaises(ValueError):
                operation([0, 0, 0], 10, max_scale_m=val)

    def test_thin_axis_roundtrip(self):
        # An older trained Gaussian can have a numerically flat axis.
        path = self.root / "thin.ply"
        data = ply.read_ply(self.layers / "static.ply")
        scales = data[:, ply.FIELDS["scaling"]]
        scales[:3, 2] = [-40.043, -67.7, -128.578]
        ply.write_ply(path, len(data), [data])
        np.testing.assert_array_equal(ply.read_ply(path), data)
        scales[0, 0] = 46.0
        large = self.root / "overflow.ply"
        ply.write_ply(large, len(data), [data])
        with self.assertRaisesRegex(ValueError, "log scales"):
            ply.read_ply(large)
        data[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid Gaussian"):
            ply.write_ply(self.root / "nan.ply", len(data), [data])

    def test_file_checks(self):
        with self.assertRaises(ValueError):
            compose_layers(self.layers, move=[(12, np.inf, 0, 0)])
        write_json(self.root / "outside.json", {})
        self.info["actors"][0]["trajectory"] = "../outside.json"
        write_json(self.manifest, self.info)
        with self.assertRaisesRegex(ValueError, "within"):
            compose_layers(self.layers)
        path = self.layers / "dynamic.ply"
        path.write_bytes(path.read_bytes()[:-1])
        self.assertRaises(ValueError, ply.read_ply, path)
