"""Versioned inference checkpoints. No image buffers or optimizer state."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

FORMAT = "instantdrive-1"
RESIDUAL_FORMAT = "instantdrive-smpl-residual-1"


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temp, path)


def snapshot(path, meta, scene, views, actors, compact_box_mult, *, retained=None):
    """Save once and optionally share the CPU tensors with the layer writer."""
    g = scene.gaussians
    p = g.gaussian_parameters
    n = len(p.xyz)
    # The exponent bytes for the final 32-point record can lie beyond the
    # logical last row. Preserve exactly the active blocks, including its tail.
    packed = p.sh_rest.as_strided(((n + 31) // 32 * 32, 47), (47, 1))
    stack, center = views.stacked_transforms
    tensors = {
        "xyz": p.xyz,
        "opacity": p.opacity,
        "scaling": p.scaling,
        "rotation": p.rotation,
        "dc": p.dc,
        "sh_rest": packed,
        "view": stack,
        "center": center,
        "reference": views.reference,
        "k": views.settings,
        "affine": views.variables[:, :12],
        "sky": views.sky[..., :3],
        "poses": actors.poses,
        "valid": actors.valid,
        "inv_height": actors.height,
        "field": actors.field[..., :3],
        "joints": actors.joints,
        "binding": actors.binding,
        "bones": actors.bones,
    }
    if views.temporal_rgb is not None:
        tensors["temporal_rgb"] = views.temporal_rgb[..., :3]
    if getattr(views, "body_residual", None) is not None:
        if getattr(views, "residual_plan", None) is not None:
            from .adaptive import expand

            tensors["body_residual"] = expand(views.body_residual, views.residual_plan)
        else:
            tensors["body_residual"] = views.body_residual[..., :3]
    finite = [torch.isfinite(t).all() for t in tensors.values() if t.is_floating_point()]
    if not torch.stack(finite).all().item():
        raise FloatingPointError("Non-finite model parameters")
    state = {
        "format": RESIDUAL_FORMAT if "body_residual" in tensors else FORMAT,
        "scene": meta["source"],
        "dataset": meta.get("dataset", "waymo"),
        "fps": meta.get("fps", 10.0),
        "frames": meta["frames"],
        "cameras": meta["cameras"],
        "sh_degree": int(g.active_sh_degree),
        "extent": scene.cameras_extent,
        "compact_box_mult": compact_box_mult,
        "filter_variance": views.filter_variance,
        "transmittance_stop": views.transmittance_stop,
        "tracks": actors.tracks,
        "offsets": actors.offsets,
        "dimensions": actors.dimensions,
        "tensors": {k: v.detach().contiguous().cpu() for k, v in tensors.items()},
    }
    if views.temporal_rgb is not None:
        from .appearance import expand_rgb

        cpu = state["tensors"]
        cpu["temporal_rgb"] = expand_rgb(
            cpu["temporal_rgb"], views.tint_layout, views.tint_knots, actors.offsets
        )
    temp = path.with_suffix(".tmp")
    with temp.open("xb") as fp:
        torch.save(state, fp)
    os.replace(temp, path)
    if retained is not None:
        retained.update(state)
    return path.stat().st_size


def validate(state):
    if "tensors" not in state:
        raise ValueError("Missing checkpoint tensors")
    residual = "body_residual" in state["tensors"]
    if state.get("format") != (RESIDUAL_FORMAT if residual else FORMAT):
        raise ValueError("Unknown checkpoint version")
    t = state["tensors"]
    n = len(t["xyz"])
    a, c, f, h, car_points, _chunks, knots, axes = state["dimensions"]
    offsets = state["offsets"]
    m = state["frames"]
    v = m * len(state["cameras"])
    size = t["sky"].shape[1]
    if (
        not 0 < m <= 10000
        or not 0 < a == len(state["tracks"]) == c + f + h
        or min(c, f, h) < 0
        or len(offsets) != a + 1
        or offsets[0] != 0
        or offsets[c] != car_points
        or offsets[-1] > n
        or any(r <= l for l, r in itertools.pairwise(offsets))
        or axes not in (1, 3)
        or not 2 <= knots <= 256
        or any(y - x != 6890 for x, y in zip(offsets[c + f :], offsets[c + f + 1 :]))
        or not 0 < size <= 4096
        or not 0 <= state["sh_degree"] <= 3
        or len(state["cameras"]) not in (5, 6)
        or not 0 < state.get("fps", 10.0) <= 1000
    ):
        raise ValueError("Invalid checkpoint dimensions")
    shapes = {
        "xyz": (n, 3),
        "opacity": (n, 1),
        "scaling": (n, 3),
        "rotation": (n, 4),
        "dc": (n, 1, 3),
        "sh_rest": ((n + 31) // 32 * 32, 47),
        "view": (v, 4, 4),
        "center": (v, 3),
        "reference": (v, 4, 4),
        "k": (v, 8),
        "affine": (v, 12),
        "sky": (6, size, size, 3),
        "poses": (m, a, 4, 4),
        "valid": (m, a),
        "inv_height": (a,),
        "field": (f, axes, knots, 3, 3),
        "joints": (h, 6890, 4),
        "binding": (h, 6890, 4, 4),
        "bones": (m, h, 24, 3, 4),
    }
    if "temporal_rgb" in t:
        colors = t["temporal_rgb"]
        if colors.ndim != 3 or not (2 <= len(colors) <= 128):
            raise ValueError("Invalid temporal appearance knot count")
        shapes["temporal_rgb"] = (len(colors), offsets[-1], 3)
    if residual:
        delta = t["body_residual"]
        if not h or delta.ndim != 4 or not 2 <= len(delta) <= min(m, 128):
            raise ValueError("Invalid SMPL residual dimensions")
        shapes["body_residual"] = (len(delta), h, 6890, 3)
    if "appearance_poses" in t:
        shapes["appearance_poses"] = shapes["poses"]
    types = {"sh_rest": torch.int8, "joints": torch.int32, "valid": torch.bool}
    for key, shape in shapes.items():
        if tuple(t[key].shape) != shape or t[key].dtype != types.get(key, torch.float32):
            raise ValueError(f"Unexpected {key} shape/dtype {tuple(t[key].shape)}, {t[key].dtype}")
    if not torch.equal(t["view"][:, 2, 3], torch.arange(v)) or (
        h and (t["joints"].min() < 0 or t["joints"].max() >= 24)
    ):
        raise ValueError("Invalid camera or joint index")
    for j, camera in enumerate(state["cameras"]):
        if camera["id"] != j or not (0 < camera["width"] <= 4096 and 0 < camera["height"] <= 4096):
            raise ValueError("Invalid camera dimensions")


def output_shapes(cameras, width=None, reference=None):
    """Round once from sensor dimensions, even when the training height was rounded."""
    if width is None:
        return [(k["width"], k["height"]) for k in cameras]
    if not (64 <= width <= 3840 and width % 2 == 0):
        raise ValueError("Output width must be even, between 64 and 3840")
    shapes = []
    for k in cameras:
        source = k.get("source_wh")
        # Early v1 checkpoints lack sensor dimensions. Recover them from the
        # reference image when comparing across resolutions.
        if source is None and reference is not None:
            from PIL import Image

            with Image.open(reference / "images" / f"000_{k['id']}.jpg") as img:
                source = img.size
        w, h = source if source is not None else (k["width"], k["height"])
        if not all(type(x) is int and x > 0 for x in (w, h)):
            raise ValueError("Invalid source dimensions")
        height = round(h * width / w)
        if not 0 < height <= 4096:
            raise ValueError("Invalid output height")
        shapes.append((width, height))
    return shapes


class Renderer:
    """The CUDA backend binds one scene per process. Keep its buffers alive."""

    def __init__(self, path, width=None, offset=0.0, *, evaluate=None):
        from .engine import GaussianParameters, backend, prepare_render_state

        state = (
            dict(path)
            if isinstance(path, dict)
            else torch.load(Path(path), map_location="cpu", weights_only=True)
        )
        validate(state)
        self.info = state
        cpu = state.pop("tensors")
        self.reference_root = None
        if evaluate is not None:
            from .waymo import resolve_scene

            self.reference_root = resolve_scene(evaluate, state["scene"])
        self.frames = m = state["frames"]
        self.num_cameras = nc = len(state["cameras"])
        self.shapes = output_shapes(state["cameras"], width, self.reference_root)
        t = {k: value.cuda() for k, value in cpu.items()}
        self.params = GaussianParameters(
            *(t[k] for k in ("xyz", "opacity", "scaling", "rotation", "dc")), t["sh_rest"][: len(t["xyz"])]
        )
        g = SimpleNamespace(gaussian_parameters=self.params, active_sh_degree=state["sh_degree"])
        scene = SimpleNamespace(
            gaussians=g, cameras_extent=state["extent"], background=torch.zeros(3, device="cuda")
        )
        self.render_state = prepare_render_state(scene, state["compact_box_mult"], fp16_image=True)
        dims = state["dimensions"]
        a, _c, _f, h, cars, chunks, _knots, _axes = dims
        ranges = []
        for j, (l, r) in enumerate(zip(state["offsets"], state["offsets"][1:])):
            ranges.extend((i, min(i + 128, r), j, 0) for i in range(l, r, 128))
        if chunks != len(ranges):
            raise ValueError("Bad motion chunk count")
        n = state["offsets"][-1]
        sizes = torch.tensor([y - x for x, y in zip(state["offsets"], state["offsets"][1:])], device="cuda")
        owner = torch.repeat_interleave(
            torch.arange(a, device="cuda", dtype=torch.int32), sizes, output_size=n
        )
        ranges = torch.tensor(ranges, device="cuda", dtype=torch.int32)
        self.view, self.center = t["view"], t["center"]
        if offset:
            # Translate the full rig along the original front-camera right axis.
            direction = t["reference"][::nc, :3, 0].repeat_interleave(self.num_cameras, dim=0)
            self.center.add_(direction * float(offset))
            self.view[:, 3, :3] = -(self.center[:, None, :] @ self.view[:, :3, :3]).squeeze(1)
        # bind_actors regenerates all 3x4 view matrices with the same
        # CUDA arithmetic as the last camera and pose updates.
        objview = torch.empty((nc * m, a, 4, 4), device="cuda")
        objview[:, :, :3, 3] = self.view[:, None, :3, 3]
        objview[:, :, 3, 3] = t["valid"].repeat_interleave(self.num_cameras, dim=0)
        self.axes = torch.cat(
            (self.view[:, :3, :3].transpose(1, 2).flatten(1), self.view[:, :2, 3]), 1
        ).contiguous()

        def buf(*shape, dtype=torch.float32):
            return torch.empty(shape, device="cuda", dtype=dtype)

        def integer(*shape):
            return buf(*shape, dtype=torch.int32)

        v = nc * m
        pix = max(w * h for w, h in self.shapes)
        cap = len(t["xyz"]) + 1
        variables = torch.nn.functional.pad(t["affine"], (0, 12))
        sky = torch.nn.functional.pad(t["sky"], (0, 1))
        field = torch.nn.functional.pad(t["field"], (0, 13))
        # Unused training slots alias the corresponding allocations in render
        # mode. No per-image masks, loss targets or optimizer history are loaded.
        self.buffers = [
            self.view,
            self.center,
            t["reference"],
            t.get("appearance_poses", t["poses"]).clone(),
            t["poses"],
            objview,
            t["k"],
            variables,
            variables,
            variables,
            buf(v, 24, 256),
            sky,
            sky,
            sky,
            sky,
            integer(sky.numel() // 4),
            integer(8 + v),
            buf(0, dtype=torch.uint8),
            integer(v, 2),
            buf(cap),
            buf(cap),
            integer(3 * pix),
            integer(pix),
            buf(16),
            owner,
            ranges,
            t["inv_height"],
            buf(m, a, 32),
            field,
            buf(2, n, 4),
            buf(2, n, 2, 3),
            t["joints"],
            t["binding"],
            t["bones"],
            buf(m, h, 24, 32),
            integer(24, 2),
            buf(2, n - h * 6890 - cars, 2),
        ]
        self._poses, self._objview = t["poses"], objview
        self._sky, self._affine = sky, variables
        self._objects_only = False
        tint = t.get("temporal_rgb")
        self._tint = None if tint is None else torch.nn.functional.pad(tint, (0, 1))
        if self._tint is not None:
            self.buffers.append(self._tint)
        delta = t.get("body_residual")
        if delta is not None:
            self.buffers.append(torch.nn.functional.pad(delta, (0, 1)))
        self._drive_dims = [
            n,
            m,
            sky.size(1),
            cap,
            1,
            0,
            1,
            pix,
            *dims,
            1,
            0,
            0 if tint is None else len(tint),
            1,
            0,
            0,
            0,  # static bounds are disabled for rendering
            nc,
            *([len(delta)] if delta is not None else []),
        ]
        self._drive_render = [0.0] * 11 + [
            1.0,
            state.get("filter_variance", 0.3),
            state.get("transmittance_stop", 1.0 / 8192),
            1.0,
            0.0,
            0.0,
        ]
        backend.bind_actors(self._drive_dims, self._drive_render, self.buffers)
        self.empty = buf(0, dtype=torch.uint8)

    def update_tracks(self, poses, valid, *, objects_only=False):
        """Interactive preview. Reuse the full cloud and rebind object views in place."""
        from .engine import GaussianParameters, backend

        if poses.shape != self._poses.shape or valid.shape != poses.shape[:2]:
            raise ValueError("Mismatched pose or visibility dimensions")
        self._poses.copy_(poses)
        self._objview[:, :, 3, 3].copy_(valid.repeat_interleave(self.num_cameras, dim=0))
        if objects_only != self._objects_only:
            if objects_only:
                n = self.info["offsets"][-1]
                self._saved = (self._sky.clone(), self._affine.clone())
                self._sky.zero_()
                self._affine[:, 3:12:4] = 0
                keys = ("xyz", "opacity", "scaling", "rotation", "dc", "sh_rest")
                params = GaussianParameters(*(getattr(self.params, k)[:n] for k in keys))
            else:
                self._sky.copy_(self._saved[0])
                self._affine.copy_(self._saved[1])
                del self._saved
                params = self.params
            model = SimpleNamespace(gaussian_parameters=params, active_sh_degree=self.info["sh_degree"])
            self.render_state.set_gaussians(model)
            self._objects_only = objects_only
        backend.bind_actors(self._drive_dims, self._drive_render, self.buffers)

    def render(self, frame, camera):
        from .engine import Camera

        if not (0 <= frame < self.frames and 0 <= camera < self.num_cameras):
            raise IndexError((frame, camera))
        c = self.info["cameras"][camera]
        w, h = self.shapes[camera]
        uid = frame * self.num_cameras + camera
        cam = Camera(
            uid,
            h,
            w,
            self.view[uid],
            self.center[uid],
            self.axes[uid],
            c["width"] / (2 * c["K"][0][0]),
            c["height"] / (2 * c["K"][1][1]),
            self.empty,
            0,
            self.empty,
        )
        return self.render_state.render(cam).float().clamp_(0.0, 1.0)
