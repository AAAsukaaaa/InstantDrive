"""Portable static, per-actor and motion layers for lossless scene editing."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import ply
from .checkpoint import validate, write_json
from .layer_motion import bake_dynamic, motion_cache
from .track_index import write_index

FORMAT = "instantdrive-layers-1"
ENVIRONMENT = {"view", "center", "reference", "k", "affine", "sky", "inv_height"}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _child(root, relative):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Expected a file within the layer folder, got {relative}")
    return path


def original_visibility(state):
    """Recover time support even if an edited checkpoint currently hides a track."""
    valid = state["tensors"]["valid"].clone()
    muted = state.get("hidden_tracks", {})
    for j, track in enumerate(state["tracks"]):
        timeline = muted.get(str(track["id"]))
        if timeline is not None:
            if len(timeline) != state["frames"] or not all(type(x) is bool for x in timeline):
                raise ValueError("Invalid hidden track timeline")
            valid[:, j] = torch.tensor(timeline, dtype=torch.bool)
    return valid


def set_visibility(state, timeline, hidden):
    metadata = {}
    valid = timeline.clone()
    for j, track in enumerate(state["tracks"]):
        if track["id"] in hidden:
            metadata[str(track["id"])] = timeline[:, j].tolist()
            valid[:, j] = False
        track["active_frames"] = int(valid[:, j].sum())
    state["tensors"]["valid"] = valid
    state.pop("hidden_tracks", None)
    if metadata:
        state["hidden_tracks"] = metadata


def _save_track(root, state, j, original):
    tensors = state["tensors"]
    _, cars, fields, *_ = state["dimensions"]
    left, right = state["offsets"][j : j + 2]
    track = state["tracks"][j]
    name = f"actors/{int(track['id']):05d}"
    ply.write_ply(root / (name + ".ply"), right - left, [ply.vertices(tensors, left, right)])
    live = original[:, j].numpy()
    # One line per frame keeps trajectories human-editable.
    poses = tensors["poses"][:, j].tolist()
    with (root / (name + ".json")).open("x", encoding="utf8") as fp:
        fp.write("[\n")
        for frame, pose in enumerate(poses):
            item = {"frame": frame, "visible": bool(live[frame]), "object_to_world": pose}
            fp.write(("  " if not frame else ",\n  ") + json.dumps(item, allow_nan=False))
        fp.write("\n]\n")
    record = {
        "id": track["id"],
        "kind": track["kind"],
        "node": track["node"],
        "points": right - left,
        "ply": name + ".ply",
        "trajectory": name + ".json",
        "enabled": str(track["id"]) not in state.get("hidden_tracks", {}),
        "translation_m": [0, 0, 0],
        "yaw_deg": 0,
    }
    if "temporal_rgb" in tensors:
        record["temporal_rgb"] = name + ".rgb.npz"
        np.savez(
            root / record["temporal_rgb"],
            residual=tensors["temporal_rgb"][:, left:right].numpy(),
            reference_xyz=tensors["xyz"][left:right].numpy(),
        )
    if j >= cars:
        record["deformation"] = name + ".npz"
        if j < cars + fields:
            np.savez(root / record["deformation"], field=tensors["field"][j - cars].numpy())
        else:
            h = j - cars - fields
            extra = {}
            if "body_residual" in tensors:
                extra["body_residual"] = tensors["body_residual"][:, h].numpy()
            np.savez(
                root / record["deformation"],
                bones=tensors["bones"][:, h].numpy(),
                binding=tensors["binding"][h].numpy(),
                joints=tensors["joints"][h].numpy(),
                rest_xyz=tensors["xyz"][left:right].numpy(),
                **extra,
            )
    return record


def load_model(path):
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    validate(state)
    return state


def export_layers(model, output, frame=None):
    """Export a self-contained folder. The original checkpoint is never modified."""
    started = time.perf_counter()
    if isinstance(model, dict):
        state = model
        validate(state)
    else:
        state = load_model(model)
    tensors = state["tensors"]
    left, n = state["offsets"][-1], len(tensors["xyz"])
    if frame is None:
        counts = tensors["valid"].sum(1).numpy()
        best = np.flatnonzero(counts == counts.max())
        frame = int(best[len(best) // 2])
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new layer folder, {output} already exists")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".layers-") as tmp:
        root = Path(tmp) / "scene"
        (root / "actors").mkdir(parents=True)
        env = {k: v for k, v in state.items() if k != "tensors"}
        env["tensors"] = {k: tensors[k] for k in ENVIRONMENT}
        # Exponent bytes and padding are enough to round-trip the original
        # quantization. No backup Gaussian cloud is read during composition.
        layout = tuple(torch.from_numpy(a) for a in ply.sh_layout(tensors["sh_rest"].numpy()))
        reference = tensors.get("appearance_poses", tensors["poses"])
        torch.save(
            {"model": env, "layout": layout, "n": n, "appearance": reference}, root / "environment.pt"
        )
        ply.write_ply(
            root / "static.ply",
            n - left,
            (ply.vertices(tensors, lo, min(n, lo + 65536)) for lo in range(left, n, 65536)),
        )
        original = original_visibility(state)
        manifest = {
            "format": FORMAT,
            "scene": state["scene"],
            "frames": state["frames"],
            "dataset": state.get("dataset", "waymo"),
            "fps": state.get("fps", 10.0),
            "camera_count": len(state["cameras"]),
            "units": "metres",
            "quaternion": "wxyz",
            "environment": "environment.pt",
            "sky": True,
            "static": {"enabled": n > left, "ply": "static.ply", "points": n - left},
            "actors": [_save_track(root, state, j, original) for j in range(len(state["tracks"]))],
            "snapshot": bake_dynamic(state, root / "dynamic.ply", frame),
        }
        if "temporal_rgb" in tensors:
            manifest["tint_knots"] = len(tensors["temporal_rgb"])
        manifest["actor_index"] = "actors.csv"
        write_index(root / manifest["actor_index"], state, manifest["actors"], original)
        write_json(root / "layers.json", manifest)
        root.rename(output)
    report = {
        "layers": str(output),
        "static_points": n - left,
        "actor_points": left,
        "actors": len(state["tracks"]),
        "snapshot_frame": frame,
        "export_sec": time.perf_counter() - started,
    }
    print(json.dumps(report, ensure_ascii=False))
    return report


def _motion(root, record, frames, shift, yaw):
    rows = _read_json(_child(root, record["trajectory"]))
    if len(rows) != frames or any(
        row["frame"] != i or type(row["visible"]) is not bool for i, row in enumerate(rows)
    ):
        raise ValueError("Expected a visibility flag and pose for every frame in order")
    pose = np.asarray([row["object_to_world"] for row in rows], dtype=np.float32)
    valid = np.array([row["visible"] for row in rows], dtype=bool)
    if pose.shape != (frames, 4, 4) or not np.isfinite(pose).all():
        raise ValueError("Expected finite 4 x 4 object-to-world matrices")
    r = pose[valid, :3, :3]
    if not (
        np.allclose(pose[valid, 3], [0, 0, 0, 1], atol=1e-5)
        and np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=2e-4)
        and np.allclose(np.linalg.det(r), 1.0, atol=2e-4)
    ):
        raise ValueError(f"Invalid rigid transform for actor {record['id']}")
    adjust_pose(pose, valid, shift, yaw)
    return torch.from_numpy(pose), torch.from_numpy(valid)


def motion_curve(keys, frames):
    """World deltas from (frame,x,y,z,yaw) keys. Hold endpoints, use shortest angles."""
    a = np.array(keys, dtype=np.float64, copy=True)
    if (
        a.ndim != 2
        or a.shape[1] != 5
        or not len(a)
        or not np.isfinite(a).all()
        or any(type(k[0]) is not int for k in keys)
        or a[0, 0] < 0
        or a[-1, 0] >= frames
        or np.any(np.diff(a[:, 0]) <= 0)
    ):
        raise ValueError("Expected ordered, unique keyframes [frame,x,y,z,yaw] inside the sequence")
    a[:, 4] = np.unwrap(a[:, 4], period=360.0)
    steps = np.arange(frames)
    curve = np.stack([np.interp(steps, a[:, 0], c) for c in a[:, 1:].T], axis=1)
    curve[:, 3] = (curve[:, 3] + 180) % 360 - 180
    return curve


def adjust_pose(pose, valid, shift, yaw, keys=()):
    """Apply one world-frame edit with identical rounding in the CLI and editor."""
    if keys:
        keys_at = motion_curve(keys, len(pose))[valid]
        if len(keys_at):
            pose[valid, :3, :3] = (
                Rotation.from_euler("z", yaw + keys_at[:, 3], degrees=True).as_matrix()
                @ pose[valid, :3, :3]
            )
            pose[valid, :3, 3] += shift + keys_at[:, :3]
        return
    if yaw:
        pose[valid, :3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ pose[valid, :3, :3]
    if np.any(shift):
        pose[valid, :3, 3] += shift


def _flag(value):
    if type(value) is not bool:
        raise ValueError("Layer switches must be JSON true or false")
    return value


def _deform(root, record, data, skeleton):
    with np.load(_child(root, record["deformation"]), allow_pickle=False) as f:
        if not skeleton:
            return {"field": torch.from_numpy(f["field"])}
        if len(data) != 6890 or not np.array_equal(data[:, :3], f["rest_xyz"]):
            raise ValueError(
                "Skinned vertices need their original order and bind positions. "
                "Edit the trajectory, bindings, bones, appearance or a baked world-space snapshot."
            )
        keys = ["bones", "joints", "binding"]
        if "body_residual" in f:
            keys.append("body_residual")
        return {key: torch.from_numpy(f[key]) for key in keys}


def _load_rgb(root, record, knots, data):
    name = record.get("temporal_rgb")
    if not name:
        return torch.zeros((knots, len(data), 3), dtype=torch.float32)
    with np.load(_child(root, name), allow_pickle=False) as f:
        rgb, original = f["residual"], f["reference_xyz"]
    if rgb.shape != (knots, len(original), 3) or original.shape != (len(original), 3) or not len(original):
        raise ValueError("Inconsistent temporal color and reference geometry")
    # Preserve vertex identity for edits in place. Match positions after pruning or insertion.
    if len(data) != len(original):
        from scipy.spatial import cKDTree

        _, idx = cKDTree(original).query(data[:, :3])
        rgb = rgb[:, idx]
    return torch.from_numpy(rgb)


def _moves(items, size):
    changes = {}
    for track, *values in items:
        key = int(track)
        delta = np.asarray(values, dtype=np.float64)
        if key in changes or delta.shape != (size,) or not np.isfinite(delta).all():
            raise ValueError("Each transform requires a unique ID and finite values")
        changes[key] = delta
    return changes


@dataclass(frozen=True)
class Transform:
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    hidden: bool = False
    keys: tuple[tuple[int, float, float, float, float], ...] = ()


def read_changes(state, source):
    """Parse the same edits for interactive playback and offline composition."""
    doc = _read_json(Path(source)) if isinstance(source, (str, Path)) else source
    if not isinstance(doc, dict) or doc.get("scene") != state["scene"]:
        raise ValueError("Wrong scene in changes file")
    frame = doc.get("frame")
    if frame is not None and (type(frame) is not int or not 0 <= frame < state["frames"]):
        raise ValueError("Saved frame outside scene")
    camera = doc.get("camera")
    if camera is not None and (type(camera) is not int or not 0 <= camera < len(state["cameras"])):
        raise ValueError("Saved camera outside scene")
    ids = {track["id"] for track in state["tracks"]}
    selected = doc.get("selected")
    if selected is not None and (type(selected) is not int or selected not in ids):
        raise ValueError("Unknown selected actor")
    static, local = doc.get("static", []), doc.get("actor_brushes", [])
    if not all(isinstance(group, list) for group in (static, local, doc.get("changes"))):
        raise ValueError("Expected a changes list and optional brush lists")
    if any(not isinstance(e, dict) or "id" in e for e in static):
        raise ValueError("Expected static brushes without an ID")
    if any(not isinstance(e, dict) or type(e.get("id")) is not int or e["id"] not in ids for e in local):
        raise ValueError("Expected a known integer actor ID for a local edit")
    order = doc.get("brush_order", "s" * len(static) + "a" * len(local))
    if (
        not isinstance(order, str)
        or len(order) != len(static) + len(local)
        or order.count("s") != len(static)
        or order.count("a") != len(local)
    ):
        raise ValueError("Invalid brush order")
    streams = {"s": iter(static), "a": iter(local)}
    brushes = [next(streams[k]) for k in order]
    transforms = {}
    for edit in doc["changes"]:
        if not isinstance(edit, dict) or not {"id", "translation_m", "yaw_deg", "hidden"} <= edit.keys():
            raise ValueError("Incomplete trajectory change")
        k = edit["id"]
        if type(k) is not int or k not in ids or k in transforms:
            raise ValueError("Expected known and unique integer IDs")
        delta = np.asarray(edit["translation_m"], dtype=np.float64)
        theta = float(edit["yaw_deg"])
        if delta.shape != (3,) or not np.isfinite(delta).all() or not np.isfinite(theta):
            raise ValueError("Invalid transformation in changes file")
        keys = edit.get("keyframes", [])
        if not isinstance(keys, list):
            raise TypeError("Expected a keyframe list")
        if keys:
            motion_curve(keys, state["frames"])
        transforms[k] = Transform(
            tuple(delta.tolist()), theta, _flag(edit["hidden"]), tuple(tuple(row) for row in keys)
        )
    return transforms, brushes, (frame, camera, selected)


def compose_layers(
    path,
    *,
    hide=(),
    move=(),
    yaw=(),
    static_only=False,
    dynamic_only=False,
    only=(),
    static_edits=None,
    changes=None,
):
    """Use the PLY and trajectory files as authoritative input, never the preview."""
    root = Path(path).expanduser().resolve(strict=True)
    if root.is_file():
        root = root.parent
    info = _read_json(root / "layers.json")
    if info.get("format") != FORMAT:
        raise ValueError("Unknown layer format")
    source = torch.load(_child(root, info["environment"]), map_location="cpu", weights_only=True)
    state = source["model"]
    tensors = state["tensors"]
    if set(tensors) != ENVIRONMENT:
        raise ValueError("Unexpected environment tensors")
    a, cars, fields, bodies, _, _, knots, axes = state["dimensions"]
    frames = state["frames"]
    records = {obj["id"]: obj for obj in info["actors"]}
    ids = {track["id"] for track in state["tracks"]}
    if (
        ids != records.keys()
        or len(records) != len(info["actors"])
        or len(ids) != a
        or info["scene"] != state["scene"]
        or info["frames"] != frames
    ):
        raise ValueError("Inconsistent scene, frames or track IDs")
    replay = {}
    point_edits = []
    if changes is not None:
        if static_edits is not None or move or yaw:
            raise ValueError("Use one editor changes file or individual transforms")
        transforms, brushes, _ = read_changes(state, changes)
        if not (dynamic_only or only):
            static_edits = [e for e in brushes if "id" not in e]
        point_edits = [e for e in brushes if "id" in e]
        for k, transform in transforms.items():
            records[k]["enabled"] = not transform.hidden
            replay[k] = (np.asarray(transform.offset), transform.yaw, transform.keys)
    shifts, angles = _moves(move, 3), _moves(yaw, 1)
    missing = (set(hide) | set(only) | shifts.keys() | angles.keys()) - ids
    if missing:
        raise ValueError(f"Unknown actor IDs {sorted(missing)}")
    if sum(map(bool, (static_only, dynamic_only, only))) > 1 or set(hide) & set(only):
        raise ValueError("Conflicting layer filters")

    chunks, offsets, transforms, active = [], [0], [], []
    hidden = set()
    colors = []
    tint = info.get("tint_knots", 0)
    if type(tint) is not int or (tint != 0 and not 2 <= tint <= 128):
        raise ValueError("Invalid temporal color size")
    aux = {k: [] for k in ("field", "bones", "joints", "binding")}
    for j, track in enumerate(state["tracks"]):
        key = track["id"]
        record = records[key]
        if track["node"] != record["node"] or track["kind"] != record["kind"]:
            raise ValueError(f"Changed motion type for ID {key}")
        shift = np.asarray(record["translation_m"], dtype=np.float64)
        if shift.shape != (3,) or not np.isfinite(shift).all():
            raise ValueError("translation_m must contain three finite numbers")
        shift += shifts.get(key, 0)
        angle = float(record["yaw_deg"]) + (float(angles[key][0]) if key in angles else 0)
        if not np.isfinite(angle):
            raise ValueError("Invalid yaw")
        enabled = (
            _flag(record["enabled"]) and not static_only and key not in hide and (not only or key in only)
        )
        if not enabled:
            hidden.add(key)
        pose, valid = _motion(root, record, frames, shift, angle)
        if key in replay:
            adjust_pose(pose.numpy(), valid.numpy(), *replay[key])
        transforms.append(pose)
        active.append(valid)
        data = ply.read_ply(_child(root, record["ply"]))
        if not len(data):
            raise ValueError(f"Empty actor {key}. Use enabled=false to remove a track")
        if j >= cars:
            for k, value in _deform(root, record, data, j >= cars + fields).items():
                aux.setdefault(k, []).append(value)
        if tint:
            colors.append(_load_rgb(root, record, tint, data))
        track["points"] = len(data)
        offsets.append(offsets[-1] + len(data))
        chunks.append(data)
    if tint:
        tensors["temporal_rgb"] = torch.cat(colors, 1)
    tensors["poses"] = torch.stack(transforms, 1)
    reference = source.get("appearance")
    if reference is not None and not torch.equal(reference, tensors["poses"]):
        tensors["appearance_poses"] = reference
    set_visibility(state, torch.stack(active, 1), hidden)
    empty = {
        "field": (0, axes, knots, 3, 3),
        "bones": (frames, 0, 24, 3, 4),
        "joints": (0, 6890, 4),
        "binding": (0, 6890, 4, 4),
    }
    for k, items in aux.items():
        dtype = torch.int32 if k == "joints" else torch.float32
        tensors[k] = (
            torch.stack(items, dim=int(k in ("bones", "body_residual")))
            if items
            else torch.empty(empty[k], dtype=dtype)
        )
    motion_blocks = sum((len(c) + 127) // 128 for c in chunks)
    state["dimensions"] = [a, cars, fields, bodies, offsets[cars], motion_blocks, knots, axes]
    same_groups = offsets == state["offsets"]
    state["offsets"] = offsets
    objects_only = bool(dynamic_only or only)
    if _flag(info["static"]["enabled"]) and not objects_only:
        chunks.append(ply.read_ply(_child(root, info["static"]["ply"])))
    if objects_only or not _flag(info["sky"]):
        tensors["sky"].zero_()
        tensors["affine"][:, 3::4] = 0
    data = np.concatenate(chunks)
    del chunks
    for key, section in ply.FIELDS.items():
        t = torch.from_numpy(np.ascontiguousarray(data[:, section]))
        tensors[key] = t.unsqueeze(1) if key == "dc" else t
    layout = None
    if same_groups and len(data) <= source["n"]:
        table, tail = (a.numpy() for a in source["layout"])
        layout = table[: (len(data) + 31) // 32], tail if len(data) == source["n"] else np.zeros_like(tail)
    tensors["sh_rest"] = torch.from_numpy(ply.pack(data[:, ply.REST], layout))
    if point_edits != []:
        from .actor_brush import apply_actor_edits

        apply_actor_edits(state, point_edits)
    if static_edits is not None:
        from .static_edits import apply_edits

        if objects_only:
            raise ValueError("Static edits require the background")
        apply_edits(
            state, _read_json(Path(static_edits)) if isinstance(static_edits, (str, Path)) else static_edits
        )
    validate(state)
    if any(t.is_floating_point() and not torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Non-finite values after editing")
    return state


def export_motion(path, output, frames=None, *, only=(), hide=(), changes=None, move=(), yaw=()):
    """Bake active actors to a new world-space PLY sequence on CPU, loading layers once."""
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new sequence folder, {output} already exists")
    state = compose_layers(
        path, dynamic_only=not only, only=only, hide=hide, changes=changes, move=move, yaw=yaw
    )
    count = state["frames"]
    selected = list(range(count) if frames is None else frames)
    if not selected or any(type(i) is not int or not 0 <= i < count for i in selected):
        raise ValueError(f"Expected one or more frame numbers from 0 to {count - 1}")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate frame in sequence")
    digits = max(3, len(str(count - 1)))
    index = {
        "format": "instantdrive-motion-1",
        "scene": state["scene"],
        "scene_frames": count,
        "dataset": state.get("dataset", "waymo"),
        "fps": state.get("fps", 10.0),
        "camera_count": len(state["cameras"]),
        "space": "world",
        "units": "metres",
        "quaternion": "wxyz",
        "tracks": [
            {k: track[k] for k in ("id", "kind", "node")}
            for j, track in enumerate(state["tracks"])
            if state["tensors"]["valid"][selected, j].any()
        ],
        "frames": [],
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".motion-") as tmp:
        root = Path(tmp) / "sequence"
        root.mkdir()
        cache = motion_cache(state, selected)
        for frame in sorted(selected):
            record = bake_dynamic(state, root / f"{frame:0{digits}d}.ply", frame, cache)
            index["frames"].append(record)
        write_json(root / "sequence.json", index)
        root.rename(output)
    print(f"Saved {len(selected)} dynamic frames to {output}")
    return index


def save_composition(state, output, frame=None):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    if frame is not None:
        write_json(output / "dynamic.json", bake_dynamic(state, output / "dynamic.ply", frame))
    tmp = output / "model.tmp"
    with tmp.open("xb") as fp:
        torch.save(state, fp)
    os.replace(tmp, output / "model.pt")
    print(f"Saved {len(state['tensors']['xyz']):,} Gaussians to {output / 'model.pt'}")
