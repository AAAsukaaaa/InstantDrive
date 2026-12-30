"""Compact per-track state consumed by the joint CUDA training graph."""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

NODES = ("RigidNodes", "DeformableNodes", "SMPLNodes")
NV = 6890


def device(data, dtype=torch.float32):
    return torch.as_tensor(data, device="cuda", dtype=dtype).contiguous()


def zeros(*shape, dtype=torch.float32):
    return torch.zeros(shape, device="cuda", dtype=dtype)


class Actors:
    def __init__(self, folder, meta, knots, axes):
        tracks = sorted(meta["tracks"], key=lambda m: NODES.index(m["node"]))
        self.tracks = tracks
        self.n = len(tracks)
        self.frames = meta["frames"]
        self.knots = knots
        self.axes = axes
        if axes not in (1, 3) or not 2 <= knots <= 256:
            raise ValueError("Use one or three deformation axes and 2..256 temporal knots")
        self.cars, self.warps, self.humans = [sum(t["node"] == key for t in tracks) for key in NODES]
        if self.humans:
            self.body = torch.load(Path(folder) / "body.pt", map_location="cpu", weights_only=True)
            if self.body["ids"] != [v["id"] for v in tracks[-self.humans :]]:
                raise ValueError("SMPL identity order does not match the track list")
        else:
            self.body = None
        sizes, poses, valid, xyz, rgb, owner, chunks, radii = [], [], [], [], [], [], [], []
        self.offsets = [0]
        for j, t in enumerate(tracks):
            with np.load(Path(folder) / f"track_{t['id']}.npz") as item:
                sizes.append(item["size"])
                poses.append(item["poses"])
                valid.append(item["valid"])
                v, c = item["pts"], item["colors"]
            if t["node"] == "SMPLNodes":
                poses[-1][:, :3, :3] = np.eye(3)
                v = self.body["vertices"][j - self.cars - self.warps].numpy()
                color = np.median(c, axis=0) if len(c) else np.full(3, 0.35)
                c = np.broadcast_to(color, v.shape)
                scale = np.full(NV, 0.0175)
            else:
                # KNN belongs to this instance only, even if many local
                # coordinate systems have a coincident origin.
                if len(v) >= 4:
                    distances = cKDTree(v).query(v, k=4)[0][:, 1:]
                    scale = np.sqrt(np.mean(distances**2, axis=1))
                else:
                    scale = np.full(len(v), 0.09)
                scale = np.clip(scale, 0.016, 0.19 if j < self.cars else 0.09)
            if len(v) != t["points"] or not len(v):
                raise ValueError(f"Empty or mismatched actor {t['id']}")
            xyz.append(v)
            rgb.append(c)
            radii.append(scale)
            owner.append(np.full(len(v), j, np.int32))
            start = self.offsets[-1]
            end = start + len(v)
            self.offsets.append(end)
            chunks.extend((i, min(i + 128, end), j, 0) for i in range(start, end, 128))
        self.xyz = np.concatenate(xyz).astype(np.float32)
        self.rgb = np.concatenate(rgb).astype(np.float32)
        self.radius = device(np.log(np.concatenate(radii)))[:, None]
        self.car_points = self.offsets[self.cars]
        self.count = len(self.xyz)
        self.owner = device(np.concatenate(owner), torch.int32)
        self.ranges = device(chunks, torch.int32)
        self.size = device(np.stack(sizes))
        self.height = (2.0 / self.size[:, 2]).contiguous()
        self.reference = device(np.stack(poses, axis=1))
        self.poses = self.reference.clone()
        self.valid = device(np.stack(valid, axis=1), torch.bool)
        self.state = zeros(self.frames, self.n, 32)
        self.field = zeros(self.warps, axes, knots, 3, 16)
        self.side = zeros(2, self.count - self.car_points - NV * self.humans, 2)
        self.live = zeros(2, self.count, 4)
        self.grad = zeros(2, self.count, 2, 3)
        self.joints = zeros(self.humans, NV, 4, dtype=torch.int32)
        self.binding = zeros(self.humans, NV, 4, 4)
        self.bones = zeros(self.frames, self.humans, 24, 3, 4)
        self.jstate = zeros(self.frames, self.humans, 24, 32)
        self.tree = zeros(24, 2, dtype=torch.int32)
        if self.body:
            self.skeleton()
        self.dimensions = [
            self.n,
            self.cars,
            self.warps,
            self.humans,
            self.car_points,
            len(chunks),
            self.knots,
            self.axes,
        ]
        self.tensors = [
            self.owner,
            self.ranges,
            self.height,
            self.state,
            self.field,
            self.live,
            self.grad,
            self.joints,
            self.binding,
            self.bones,
            self.jstate,
            self.tree,
            self.side,
        ]

    def init_gaussians(self, p):
        p.scaling[: self.count].copy_(self.radius.expand(-1, 3))
        p.opacity[: self.count].fill_(0.0)
        if self.humans:
            b = slice(self.count - self.humans * NV, self.count)
            p.rotation[b].zero_()
            p.rotation[b, 0] = 1.0
            p.opacity[b].fill_(-0.5)

    def skeleton(self):
        b = self.body
        source = b["template"]
        parents = source["_template_layer.parents"].tolist()
        descendants = [0] * 24
        for j in range(24):
            k = j
            while k >= 0:
                descendants[k] |= 1 << j
                k = parents[k]
        self.tree.copy_(device(list(zip(parents, descendants)), torch.int32))
        weights = device(source["W"])
        if ((weights != 0).sum(-1) > 4).any() or not torch.allclose(
            weights.sum(-1), torch.ones_like(weights[:, :, 0]), atol=1e-5, rtol=1e-5
        ):
            raise ValueError("This skinning kernel requires 1-4 influences with unit total weight")
        w, index = torch.topk(weights, 4, dim=-1)
        self.joints.copy_(index)
        vertices = device(b["vertices"])
        rest = device(source["J_canonical"])
        inverse = device(source["A0_inv"]).clone()
        inverse[..., :3, 3] -= rest
        batch = torch.arange(self.humans, device="cuda")[:, None, None]
        inv = inverse[batch, index]
        x0 = (inv[..., :3, :3] @ vertices[:, :, None, :, None]).squeeze(-1) + inv[..., :3, 3]
        self.binding[..., :3] = w[..., None] * x0
        self.binding[..., 3] = w
        q = b["quats"].reshape(-1, 4).numpy()
        rot = device(Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()).reshape(
            self.frames, self.humans, 24, 3, 3
        )
        self.jstate[..., :9] = rot.flatten(-2)
        offset = rest.clone()
        offset[:, 1:] -= rest[:, parents[1:]]
        self.jstate[..., 9:12] = offset
        self.bones[..., :3] = rot
        self.bones[..., 3] = offset
        for j, parent in enumerate(parents):
            if j == 0:
                continue
            previous = self.bones[:, :, parent]
            self.bones[:, :, j] = previous[..., :3] @ self.bones[:, :, j]
            self.bones[:, :, j, :, 3] += previous[..., 3]
        # Match DriveStudio's box-centered body placement. The origin of the
        # fixed prior skeleton stays fixed as joint rotations are optimized.
        centers = []
        for bones in self.bones.split(32):
            a = bones @ inverse
            transform = torch.einsum("hnk,fhkij->fhnij", weights, a)
            v = (transform[..., :3] @ vertices[None, ..., None]).squeeze(-1) + transform[..., 3]
            centers.append((v.amax(2) + v.amin(2)) * 0.5)
        self.center = torch.cat(centers)
        self.bones[..., 3] -= self.center[:, :, None, :]
        self.jstate[:, :, 0, 9:12] -= self.center
        if not torch.isfinite(self.bones).all():
            raise ValueError("Body prior is not finite")
