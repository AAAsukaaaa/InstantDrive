"""Five-camera targets and the shared device state for a joint update."""

import random

import numpy as np
import torch
import torch.nn.functional as F

from .engine import backend, camera_upload
from .engine.cameras import Camera, CameraSet


def sky_color(cameras):
    samples = []
    for c in cameras:
        rgb = c.rgb[::4, ::8, ::8]
        bits = c.mask_bits[::4, ::8, ::8]
        samples.append(rgb[(bits & 1) > 0])
    samples = np.concatenate(samples)
    color = np.median(samples, axis=0) if len(samples) else np.full(3, 128.0)
    return torch.tensor(color, device="cuda", dtype=torch.float32) / 255.0


class Views(CameraSet):
    def __init__(self, args, meta, schedule, actors, cameras):
        initial_color = sky_color(cameras)
        n = meta["frames"]
        cams = meta["cameras"]
        if [c["id"] for c in cams] != list(range(5)):
            raise ValueError("Expected contiguous Waymo cam ids 0..4")
        count = n * 5
        self.frames = n
        self.rigid_count = actors.count
        self.extra_every = args.extra_every
        self.edge_every = args.edge_every
        self.side_every = args.side_every
        poses = np.stack([cameras[c].cam_to_worlds.numpy() for c in range(5)], axis=1).reshape(-1, 4, 4)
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
        maxpix = max(c["width"] * ((c["height"] + 1) & ~1) for c in cams)
        # Store uniform label runs once and use a variable-length ray table. A single busy frame
        # no longer dictates the allocation for all other views.
        rows = [cameras[j].ray_sets[t] for t in range(n) for j in range(5)]
        sizes = np.asarray([len(r) for r, _, _ in rows], dtype=np.int64)
        stride = int(sizes.sum()) + count
        if stride >= 2**31 or maxpix * count >= 2**31:
            raise ValueError("Scene exceeds CUDA index range")
        self.stride = stride
        header = np.zeros((count, 2), dtype=np.int32)
        header[:, 0] = count + np.cumsum(sizes) - sizes
        self.rays = torch.from_numpy(np.concatenate([header] + [r for r, _, _ in rows])).cuda()
        packed = backend.pack_masks([c.mask_bits for c in cameras], maxpix)
        self.bits = torch.from_numpy(packed).cuda()
        del packed
        Kinfo = torch.zeros((count, 8), device="cuda")
        Kinfo[:, 6:] = torch.tensor(
            [[h, len(r) - h] for r, h, _ in rows], device="cuda", dtype=torch.float32
        )
        self.dynamic = [i for i, (_, _, active) in enumerate(rows) if active]
        del rows
        for source in cameras:
            del source.ray_sets
        self.rgb_bytes = 0
        for j, c in enumerate(cams):
            h, w, K = c["height"], c["width"], c["K"]
            source = cameras[j]
            Kinfo[j::5, :6] = torch.tensor(
                [1.0 / K[0][0], 1.0 / K[1][1], K[0][2], K[1][2], w, h], device="cuda"
            )
            rgb = torch.empty((n, 3, h, w), device="cuda", dtype=torch.uint8)
            # Bounded staging also avoids large temporary tensors on WDDM.
            for start in range(0, n, 12):
                stop = min(start + 12, n)
                part = torch.from_numpy(source.rgb[start:stop]).cuda()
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
                self.rgb_bytes += samples.numel()
                for i in range(n):
                    uid = i * 5 + j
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
                    )
            del samples, rgb, source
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
            first = [int(t) * 5 + j for t in np.linspace(0, n - 1, min(36, n), dtype=int) for j in range(5)]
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
        objview = (hv[:, None] @ self.obj.repeat_interleave(5, dim=0)).transpose(2, 3).contiguous()
        objview[:, :, :3, 3] = stack[:, None, :3, 3]
        objview[:, :, 3, 3] = self.active.repeat_interleave(5, dim=0).float()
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
        self.tint_knots = args.tint_knots
        if self.tint_knots:
            from .appearance import intervals

            self.tint_layout, total = intervals(actors.valid.cpu().numpy(), actors.offsets, self.tint_knots)
            self.drive.append(torch.from_numpy(self.tint_layout).cuda())
            self.temporal_rgb = torch.zeros((total, 4), device="cuda")
            self.drive.extend(
                (
                    self.temporal_rgb,
                    torch.zeros_like(self.temporal_rgb),
                    torch.zeros_like(self.temporal_rgb),
                )
            )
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
            if min(c.uid // 5, self.frames - 1 - c.uid // 5) < 6 and c.resolution_key == shapes[c.uid]
        ]
        side = [i for i, c in enumerate(selected) if c.uid % 5 >= 2 and c.resolution_key == shapes[c.uid]]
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
            raise RuntimeError("Not all five-camera images were sampled")
        self.coverage = {
            "full_views": int(native_counts.sum()),
            "warmup_views": int((self.counts - native_counts).sum()),
            "native_loss_pixels": sum(int(native_counts[u]) * w * h for u, (h, w) in shapes.items()),
            "min_visits_per_native_pixel": int(native_counts.min()),
            "views_with_all_native_pixels": int(np.count_nonzero(native_counts)),
        }
        return batches, selected, stacked
