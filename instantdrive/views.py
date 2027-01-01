"""Multi-camera targets and the shared device state for a joint update."""

import random

import numpy as np
import torch
import torch.nn.functional as F

from .engine import backend, camera_upload
from .engine.cameras import Camera, CameraSet
from .targets import Targets, capacity


def _rgb_stacks(images, scales, packed, verify):
    """Bound upload temporaries and keep only the storage used by each camera."""
    n, h, w, _ = images.shape
    if packed and len(scales) == 1:
        for start in range(0, n, 12):
            raw = torch.from_numpy(images[start : start + 12]).cuda().permute(0, 3, 1, 2).contiguous()
            stack = camera_upload.pack_rgb(raw)
            if verify and not torch.equal(raw, camera_upload.unpack_rgb(stack, h, w)):
                raise RuntimeError("Lossless RGB round trip failed")
            yield 0, (h, w), start, stack
            del raw, stack
        return

    rgb = torch.empty((n, 3, h, w), device="cuda", dtype=torch.uint8)
    # Bounded staging also avoids large temporary tensors on WDDM.
    for start in range(0, n, 12):
        stop = min(start + 12, n)
        part = torch.from_numpy(images[start:stop]).cuda()
        rgb[start:stop].copy_(part.permute(0, 3, 1, 2))
        del part
    for li, scale in enumerate(scales):
        hh, ww = round(h / scale), round(w / scale)
        samples = rgb
        if li:
            samples = torch.empty((n, 3, hh, ww), device="cuda", dtype=torch.uint8)
            for start in range(0, n, 8):
                x = rgb[start : start + 8]
                samples[start : start + 8].copy_(
                    F.interpolate(x.float(), (hh, ww), mode="area").round().byte()
                )
            del x
        yield li, (hh, ww), 0, samples


class Views(CameraSet):
    def __init__(self, args, meta, schedule, actors, cameras, targets=None):
        n = meta["frames"]
        cams = meta["cameras"]
        self.num_cameras = nc = len(cams)
        if nc not in (5, 6) or len(cameras) != nc or [c["id"] for c in cams] != list(range(nc)):
            raise ValueError("Expected five or six contiguous camera IDs")
        count = n * nc
        self.frames = n
        self.rigid_count = actors.count
        self.extra_every = args.extra_every
        self.edge_every = args.edge_every
        self.side_every = args.side_every
        poses = np.stack([cameras[c].cam_to_worlds.numpy() for c in range(nc)], axis=1).reshape(-1, 4, 4)
        rotations = poses[:, :3, :3].astype(np.float64)
        translations = -(rotations.transpose(0, 2, 1) @ poses[:, :3, 3:4])[:, :, 0]
        self.stacked_transforms, transforms = camera_upload.upload_camera_transforms(
            rotations, translations
        )
        stack, center = self.stacked_transforms
        self.reference = torch.tensor(poses, dtype=torch.float32, device="cuda")
        offsets = torch.tensor(
            [[c["K"][0][2] / c["width"] - 0.5, c["K"][1][2] / c["height"] - 0.5] for c in cams],
            device="cuda",
        ).repeat(n, 1)
        stack[:, :2, 3] = offsets
        stack[:, 2, 3] = torch.arange(count, device="cuda")
        axes = torch.cat([torch.stack([p[2] for p in transforms]).flatten(1), offsets], dim=1).contiguous()
        scales = [1.0] + [v for v, _ in schedule.resolution_schedule]
        self.resolution_cameras = [[None] * count for _ in scales]
        maxpix = capacity(cams)
        if targets is None:
            targets = Targets.pack(meta, cameras)
        initial_color = torch.tensor(targets.sky, device="cuda", dtype=torch.float32) / 255.0
        self.stride = stride = len(targets.rays)
        self.rays = torch.from_numpy(targets.rays).cuda()
        self.bits = torch.from_numpy(targets.bits).cuda()
        Kinfo = torch.zeros((count, 8), device="cuda")
        Kinfo[:, 6:] = torch.tensor(targets.index[:, :2], device="cuda", dtype=torch.float32)
        self.dynamic = np.flatnonzero(targets.index[:, 2]).tolist()
        del targets
        self.rgb_bytes = 0
        self.raw_rgb_bytes = 0
        self.packed_frames = 0
        self.checked_frames = 0
        for j, c in enumerate(cams):
            h, w, K = c["height"], c["width"], c["K"]
            source = cameras[j]
            Kinfo[j::nc, :6] = torch.tensor(
                [1.0 / K[0][0], 1.0 / K[1][1], K[0][2], K[1][2], w, h], device="cuda"
            )
            for li, shape, offset, samples in _rgb_stacks(source.rgb, scales, args.pack_rgb, args.verify):
                self.rgb_bytes += samples.nbytes
                self.raw_rgb_bytes += len(samples) * 3 * shape[0] * shape[1]
                if samples.dtype == torch.int32:
                    self.packed_frames += len(samples)
                    if args.verify:
                        self.checked_frames += len(samples)
                for i in range(len(samples)):
                    uid = (offset + i) * nc + j
                    view, pos, _ = transforms[uid]
                    self.resolution_cameras[li][uid] = Camera(
                        uid,
                        f"{i:03d}_{j}",
                        (view, pos, axes[uid]),
                        w / (2 * K[0][0]),
                        h / (2 * K[1][1]),
                        samples,
                        samples[i],
                        i,
                        resolution=shape,
                    )
            del samples, source
            cameras[j] = None
        print(
            f"Target storage MiB: RGB {self.rgb_bytes / 2**20:.1f}, masks {self.bits.numel() / 2**20:.1f}, depth and matte {self.rays.numel() * 4 / 2**20:.1f}",
            flush=True,
        )
        order = list(range(count))
        random.shuffle(order)
        # Spread the first few hundred views over the entire trajectory.
        # Include both endpoints before the first structural pruning event.
        if args.stratified:
            first = [
                int(t) * nc + j for t in np.linspace(0, n - 1, min(36, n), dtype=int) for j in range(nc)
            ]
            remaining = set(first)
            order = first + [k for k in order if k not in remaining]
        self.resolution_cameras = [[level[k] for k in order] for level in self.resolution_cameras]
        self.cameras = self.resolution_cameras[0]
        self.counts = np.zeros(count, np.int64)
        self.refobj = actors.reference
        self.active = actors.valid
        self.obj = actors.poses
        hv = stack.transpose(1, 2).clone()
        hv[:, 3, :3] = 0
        objview = (hv[:, None] @ self.obj.repeat_interleave(nc, dim=0)).transpose(2, 3).contiguous()
        objview[:, :, :3, 3] = stack[:, None, :3, 3]
        objview[:, :, 3, 3] = self.active.repeat_interleave(nc, dim=0).float()
        self.variables = torch.zeros((count, 24), device="cuda")
        self.settings = Kinfo
        self.object_views = objview
        self.sky = torch.zeros((6, args.sky_size, args.sky_size, 4), device="cuda")
        self.sky0 = initial_color
        self.sky[..., :3] = self.sky0
        self.counters = torch.zeros(8 + count, dtype=torch.int32, device="cuda")
        self.diag = torch.zeros(16, device="cuda")
        cap = args.capacity

        def empty_int(*size):
            return torch.empty(size, device="cuda", dtype=torch.int32)

        self.drive = [
            stack,
            center,
            self.reference,
            self.refobj,
            self.obj,
            objview,
            Kinfo,
            self.variables,
            *[torch.zeros_like(self.variables) for _ in range(2)],
            torch.zeros((count, 24, 256), device="cuda"),
            self.sky,
            *[torch.zeros_like(self.sky) for _ in range(3)],
            empty_int(self.sky.numel() // 4),
            self.counters,
            self.bits,
            self.rays,
            torch.empty(cap, device="cuda"),
            torch.zeros(cap, device="cuda"),
            empty_int(3 * maxpix),
            empty_int(maxpix),
            self.diag,
        ]
        self.drive.extend(actors.tensors)
        self.temporal_rgb = None
        self.tint_optimizer_bytes = 0
        self.tint_knots = args.tint_knots
        if self.tint_knots:
            from .appearance import intervals

            self.tint_layout, total = intervals(actors.valid.cpu().numpy(), actors.offsets, self.tint_knots)
            self.drive.append(torch.from_numpy(self.tint_layout).cuda())
            self.temporal_rgb = torch.zeros((total, 4), device="cuda")
            moments = [torch.zeros((total, 2), device="cuda", dtype=torch.int32) for _ in range(2)]
            self.tint_optimizer_bytes = sum(m.nbytes for m in moments)
            self.drive.extend((self.temporal_rgb, *moments))
        self.groups = None
        if args.static_bounds:
            self.groups = torch.zeros(((cap + 31) // 32, 8), device="cuda")
            self.drive.append(self.groups)
        self.joint_report = None
        self.residual_plan = None
        self.body_residual = None
        knots = min(getattr(args, "smpl_residual_knots", 0), n) if actors.humans else 0
        if knots:
            from .motion import NV

            if getattr(args, "smpl_adaptive", False):
                from .adaptive import plan

                knots, layout = plan(
                    actors.valid[:, -actors.humans :].cpu().numpy(),
                    meta["fps"],
                    knots,
                    args.residual_velocity,
                    args.residual_acceleration,
                )
                self.residual_plan = torch.from_numpy(layout).cuda()
            self.body_residual = torch.zeros((knots, actors.humans, NV, 4), device="cuda")
            self.drive.extend(
                [
                    self.body_residual,
                    torch.zeros_like(self.body_residual),
                    torch.zeros_like(self.body_residual),
                ]
            )
            if self.residual_plan is not None:
                self.drive.append(self.residual_plan)
                if getattr(args, "joint_confidence", False):
                    from .joint_gain import joint_gain

                    gains, self.joint_report = joint_gain(
                        args.input, actors, self.residual_plan, knots, meta["fps"]
                    )
                    self.drive.append(gains)
        self.filter_variance = args.filter_variance
        self.transmittance_stop = args.transmittance_stop
        backend.bind_actors(
            [
                actors.count,
                n,
                args.sky_size,
                cap,
                args.rays,
                args.steps,
                stride,
                maxpix,
                *actors.dimensions,
                args.sh_period,
                args.sh_cycle_start,
                args.tint_knots,
                args.actor_period,
                args.separate_until,
                args.mix_every,
                args.static_bounds,
                nc,
                *([knots] if knots else []),
                *([2 if self.joint_report else 1] if self.residual_plan is not None else []),
            ],
            [
                args.depth_weight,
                args.mask_weight,
                args.sky_lr,
                args.affine_lr,
                args.camera_lr,
                args.object_lr,
                args.dynamic,
                args.matte_weight,
                args.field_lr,
                args.joint_lr,
                args.human_weight,
                args.sh_gain,
                args.filter_variance,
                args.transmittance_stop,
                args.support_weight,
                args.tint_lr,
                float(np.log(args.actor_scale_limit)) if args.actor_scale_limit else 0.0,
                args.fit_box,
                args.box_until,
                *([args.max_actor_scale] if getattr(args, "max_actor_scale", None) is not None else []),
            ],
            self.drive,
        )

    def sample_camera_batches(self, schedule, iterations):
        batches, selected, stacked = super().sample_camera_batches(schedule, iterations)
        # Only the full-resolution level may receive an extra dynamic example.
        shapes = {c.uid: c.resolution_key for c in self.cameras}
        pool = [
            i for i, c in enumerate(selected) if c.uid in self.dynamic and c.resolution_key == shapes[c.uid]
        ]
        edges = [
            i
            for i, c in enumerate(selected)
            if min(c.uid // self.num_cameras, self.frames - 1 - c.uid // self.num_cameras) < 6
            and c.resolution_key == shapes[c.uid]
        ]
        side = [
            i
            for i, c in enumerate(selected)
            if c.uid % self.num_cameras >= 2 and c.resolution_key == shapes[c.uid]
        ]
        native_counts = np.zeros_like(self.counts)
        for step, batch in batches:
            if (
                self.side_every
                and step > len(self.cameras)
                and len(batch) == 1
                and step % self.side_every == 0
            ):
                batch[0] = random.choice(side)
            if self.edge_every and step > len(self.cameras) and step % self.edge_every == 0:
                picks = [
                    i
                    for i in edges
                    if i not in batch and selected[i].resolution_key == selected[batch[0]].resolution_key
                ]
                if picks:
                    batch[0] = random.choice(picks)
            if self.extra_every and step > len(self.cameras) and step % self.extra_every == 0:
                key = selected[batch[0]].resolution_key
                picks = [i for i in pool if i not in batch and selected[i].resolution_key == key]
                if picks:
                    batch[-1] = random.choice(picks)
            if len({selected[i].resolution_key for i in batch}) != 1:
                raise RuntimeError("Inconsistent camera shapes")
            for i in batch:
                camera = selected[i]
                self.counts[camera.uid] += 1
                if camera.resolution_key == shapes[camera.uid]:
                    native_counts[camera.uid] += 1
        if self.counts.min() == 0:
            raise RuntimeError("Not all camera images were sampled")
        self.coverage = {
            "full_views": int(native_counts.sum()),
            "warmup_views": int((self.counts - native_counts).sum()),
            "native_loss_pixels": sum(int(native_counts[u]) * w * h for u, (h, w) in shapes.items()),
            "min_visits_per_native_pixel": int(native_counts.min()),
            "views_with_all_native_pixels": int(np.count_nonzero(native_counts)),
        }
        return batches, selected, stacked
