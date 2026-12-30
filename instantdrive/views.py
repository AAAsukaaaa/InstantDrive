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
        # Use a single packed pool per view, sized to the observed depth coverage.
        largest = max(int(np.count_nonzero(cam.depth, axis=(1, 2)).max()) for cam in cameras)
        stride = ((max(args.rays, largest + args.matte_rays) + 127) // 128) * 128
        self.stride = stride
        self.rays = torch.empty((count, stride, 2), device="cuda", dtype=torch.int32)
        self.bits = torch.zeros((count, maxpix), device="cuda", dtype=torch.uint8)
        Kinfo = torch.zeros((count, 8), device="cuda")
        has_dyn = []
        for j, c in enumerate(cams):
            h, w, K = c["height"], c["width"], c["K"]
            source = cameras[j]
            rgb = torch.from_numpy(source.rgb).cuda().permute(0, 3, 1, 2).contiguous()
            bits = torch.from_numpy(source.mask_bits).cuda()
            self.bits[j::5, : w * h].copy_(bits.flatten(1))
            has_dyn.append((bits & 2).flatten(1).any(1))
            depth = torch.from_numpy(source.depth).cuda().flatten(1)
            t, pixel = torch.where((depth > 0.01) & (depth < 80.0))
            hits = torch.bincount(t, minlength=n)
            if hits.max().item() > stride:
                raise RuntimeError("Increase LiDAR ray stride for this scene")
            # Cycle through a shuffled list of real returns, without replacement
            # until the next pass. All LiDAR pixels remain available.
            ix = torch.arange(len(t), device="cuda") - (hits.cumsum(0) - hits)[t]
            order = torch.randperm(stride, device="cuda")
            perm = torch.argsort(
                order.expand(n, -1).masked_fill(
                    torch.arange(stride, device="cuda") >= hits[:, None], stride
                ),
                dim=1,
            )
            dest = perm[t, ix]
            self.rays[5 * t + j, dest, 0] = pixel.int()
            self.rays[5 * t + j, dest, 1] = depth[t, pixel].view(torch.int32)
            Kinfo[j::5, :6] = torch.tensor(
                [1.0 / K[0][0], 1.0 / K[1][1], K[0][2], K[1][2], w, h], device="cuda"
            )
            Kinfo[j::5, 6] = hits
            if args.matte_weight:
                which = torch.where(has_dyn[-1])[0]
                if len(which):
                    binary = ((bits[which] & 2) > 0).float()
                    ring = F.max_pool2d(binary[:, None], 9, 1, 4)[:, 0]
                    ft, ix = torch.where(ring.flatten(1) > 0)
                    sizes = torch.bincount(ft, minlength=len(which))
                    # Keep every target pixel in the RGB loss. For extra matte
                    # rays stratify the enlarged silhouette in row-major order.
                    starts = sizes.cumsum(0) - sizes
                    sizes = torch.minimum(sizes, (stride - hits[which]).clamp(max=args.matte_rays))
                    available = torch.diff(torch.cat([starts, starts.new_tensor([len(ft)])]))
                    ft = torch.repeat_interleave(torch.arange(len(which), device="cuda"), sizes)
                    seq = torch.arange(len(ft), device="cuda") - (sizes.cumsum(0) - sizes)[ft]
                    loc = ((seq + torch.rand(len(ft), device="cuda")) * available[ft] / sizes[ft]).long()
                    ix = ix[starts[ft] + torch.minimum(loc, available[ft] - 1)]
                    dest = torch.argsort(
                        torch.rand((len(which), stride), device="cuda").masked_fill(
                            torch.arange(stride, device="cuda") >= sizes[:, None], 2.0
                        ),
                        dim=1,
                    )[ft, seq]
                    actual = which[ft]
                    self.rays[5 * actual + j, hits[actual] + dest, 0] = ix.int()
                    self.rays[5 * actual + j, hits[actual] + dest, 1] = binary.flatten(1)[ft, ix].view(
                        torch.int32
                    )
                    Kinfo[5 * which + j, 7] = sizes.float()
                    del binary, ring, ft, seq, loc, actual, starts, sizes
            for li, scale in enumerate(scales):
                hh, ww = round(h / scale), round(w / scale)
                samples = (
                    rgb
                    if not li
                    else torch.cat(
                        [
                            F.interpolate(x.float(), (hh, ww), mode="area").round().byte()
                            for x in rgb.split(24)
                        ]
                    )
                )
                valid = torch.ones((n, 1, hh, ww), dtype=torch.uint8, device="cuda")
                rgba = torch.cat([samples, valid], 1).contiguous()
                for i in range(n):
                    uid = i * 5 + j
                    view, pos, _ = transforms[uid]
                    self.resolution_cameras[li][uid] = Camera(
                        uid,
                        f"{i:03d}_{j}",
                        (view, pos, axes[uid]),
                        w / (2 * K[0][0]),
                        h / (2 * K[1][1]),
                        rgba,
                        rgba[i],
                        i,
                    )
            # The RGB target is shared by structure estimation and the loss.
            del rgba, samples, valid, rgb, bits, depth, t, pixel, hits, perm, ix, dest
            cameras[j] = None
        self.dynamic = torch.nonzero(torch.stack(has_dyn, 1).flatten()).flatten().tolist()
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
                self.counts[selected[i].uid] += 1
        if self.counts.min() == 0:
            raise RuntimeError("Not all five-camera images were sampled")
        return batches, selected, stacked
