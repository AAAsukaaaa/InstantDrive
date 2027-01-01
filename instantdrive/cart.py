"""Optional silhouette and local geometry constraints for an annotated rigid cart."""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares

from .cart_labels import load_traces, points, silhouette


def triangulate(P, q):
    def solve(uv):
        def residual(x):
            p = P @ np.r_[x, 1.0]
            return (p[:, :2] / p[:, 2:] - uv).ravel()

        x = least_squares(residual, np.zeros(3), loss="soft_l1", f_scale=4.0).x
        return x, np.linalg.norm(residual(x).reshape(-1, 2), axis=1)

    records = [solve(uv) for uv in q.transpose(1, 0, 2)]
    return np.stack([v[0] for v in records]), np.stack([v[1] for v in records])


def structure(landmarks, radii):
    # Keep observations in the actor coordinate frame. No points added to the budget.
    q = landmarks
    arrays = []

    def line(a, b, n):
        arrays.append(np.linspace(a, b, n, endpoint=False))

    for a, b, n in [
        (0, 6, 58),
        (1, 7, 58),
        (0, 1, 18),
        (2, 3, 20),
        (2, 4, 28),
        (3, 5, 28),
        (4, 5, 20),
        (4, 6, 5),
        (5, 8, 6),
        (6, 7, 18),
    ]:
        line(q[a], q[b], n)
    for t in (0.12, 0.25, 0.38):
        a, b = (1 - t) * q[2:4] + t * q[4:6]
        line(a, b, 16)
    for i, r, n in [(6, radii[0], 24), (7, radii[0], 24), (8, radii[1], 14)]:
        angle = np.arange(n) * (2 * math.pi / n)
        arrays.append(q[i] + r * np.stack((np.cos(angle), np.zeros(n), np.sin(angle)), 1))
    return np.concatenate(arrays).astype(np.float32)


def project_alpha(x, log_scale, rot, opacity, P, resolution=100):
    """Soft projected anisotropic Gaussian union, in half-native crop pixels."""
    q = F.normalize(rot, dim=-1)
    w, a, b, c = q.unbind(-1)
    R = torch.stack(
        [
            1 - 2 * (b * b + c * c),
            2 * (a * b - w * c),
            2 * (a * c + w * b),
            2 * (a * b + w * c),
            1 - 2 * (a * a + c * c),
            2 * (b * c - w * a),
            2 * (a * c - w * b),
            2 * (b * c + w * a),
            1 - 2 * (a * a + b * b),
        ],
        -1,
    ).reshape(-1, 3, 3)
    A = R * log_scale.exp().clamp(0.001, 0.16)[:, None, :]
    obj = x @ P[:, :, :3].mT + P[:, :, 3][:, None, :]
    z = obj[:, :, 2:].clamp_min(0.1)
    uv = obj[:, :, :2] / z
    J = (P[:, None, :2, :3] - uv[..., None] * P[:, None, 2:, :3]) / z[..., None]
    L = J @ A
    cov = L @ L.mT
    xx = cov[..., 0, 0:1] + 0.25
    yy = cov[..., 1, 1:2] + 0.25
    xy = cov[..., 0, 1:2]
    den = (xx * yy - xy.square()).clamp_min(0.01)
    u = torch.arange(-6, 7, device=x.device)
    cy, cx = torch.meshgrid(u, u, indexing="ij")
    ix = uv[..., 0:1].detach().floor().long() + cx.reshape(-1)
    iy = uv[..., 1:2].detach().floor().long() + cy.reshape(-1)
    dx = ix + 0.5 - uv[..., 0:1]
    dy = iy + 0.5 - uv[..., 1:2]
    valid = (ix >= 0) & (ix < resolution) & (iy >= 0) & (iy < resolution)
    d = (yy * dx.square() + xx * dy.square() - 2 * xy * dx * dy) / den
    a = (-0.5 * d.clamp_min(0)).exp() * opacity.sigmoid().reshape(1, -1, 1)
    tau = -torch.log1p(-a.clamp_max(0.995)) * valid
    index = (ix + iy * resolution).clamp(0, resolution**2 - 1)
    raw = x.new_zeros(len(P), resolution**2).scatter_add_(1, index.flatten(1), tau.flatten(1))
    return -torch.expm1(-raw.reshape(-1, resolution, resolution))


def contour_loss(pred, target):
    # Soft foreground overlap plus a boundary band, shared across the training times.
    dims = (-2, -1)
    dice = 1 - (2 * (pred * target).sum(dims) + 1) / ((pred.square() + target.square()).sum(dims) + 1)
    edge = (F.max_pool2d(target, 3, 1, 1) + F.max_pool2d(-target, 3, 1, 1)).detach()
    err = ((pred - target).abs() * (1 + edge * 2)).sum(dims) / (target.sum(dims) + 1)
    return (dice + 0.21 * err).mean()


class Cart:
    """Extra local updates interleaved with the photometric CUDA optimizer."""

    def __init__(self, args, actors, views, meta):
        self.mode = args.cart_supervision
        self.use_geo = self.mode != "silhouette"
        self.use_mask = self.mode != "geometry"
        root = args.input
        if meta.get("dataset") != "nuscenes" or len(meta["cameras"]) != 6:
            raise ValueError("Cart constraints require six nuScenes cameras")
        track, traces, train = load_traces(args.cart_labels, root, meta["source"], meta["frames"])
        item = next(
            (i for i, v in enumerate(actors.tracks) if v["kind"] == "Pushable" and v["id"] == track), None
        )
        if item is None:
            raise ValueError(
                f"Pushable {track} is missing. Use --include-pushables and check its LiDAR support."
            )
        self.block = slice(*actors.offsets[item : item + 2])
        self.views = views
        self.item = item
        anns = json.loads((root / "instances/instances_info.json").read_text())[str(track)][
            "frame_annotations"
        ]
        matrix = dict(zip(anns["frame_idx"], anns["obj_to_world"], strict=True))
        if not traces.keys() <= matrix.keys():
            raise ValueError("Every annotated training frame needs a cart pose")
        cams = np.load(root / "camera_poses.npy")
        masks = []
        P = []
        K = []
        uids = []
        for t, row in traces.items():
            c = row[0]
            fx, fy, cx, cy = np.loadtxt(root / "intrinsics" / f"{c}.txt").ravel()[:4]
            intr = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            tr = np.linalg.solve(cams[t, c], matrix[t])
            xy = intr @ tr[:3, 3]
            if not np.isfinite(xy).all() or xy[2] <= 0.3:
                raise ValueError(f"Cart is behind or too close to the camera in training frame {t}")
            origin = (xy[:2] / xy[2]).astype(int) - 100
            intr[:2, 2] -= origin
            P.append(intr @ tr[:3])
            intr[:2] *= 0.5
            K.append(intr)
            uids.append(6 * t + c)
            masks.append(silhouette(row))
        self.uids = torch.tensor(uids, device="cuda")
        self.K = torch.tensor(np.stack(K), device="cuda", dtype=torch.float32)
        target = torch.as_tensor(np.stack(masks), device="cuda").float() / 255.0
        self.target = F.avg_pool2d(target, 2)
        self.count = len(actors.xyz[self.block])
        self.n = 0
        self.max_scale = getattr(args, "max_actor_scale", None)
        self.stats = {
            "mode": self.mode,
            "track_id": track,
            "train_indices": list(traces),
            "original_indices": [train[t] for t in traces],
            "n_points": self.count,
            "updates": 0,
            "losses": [],
        }
        if self.use_geo:
            P = np.stack(P)
            centers, err = triangulate(P, np.stack([points(row) for row in traces.values()]))
            radii = np.array([7.0, 4.0]) * np.median(P[:, 2, 3] / np.linalg.norm(P[:, 0, :3], axis=1))
            frame = structure(centers, radii)
            self.n = len(frame)
            available = max(0, self.count - actors.tracks[item]["raw_points"])
            if available < self.n:
                raise ValueError(
                    f"Cart {track} needs {self.n} interpolated points for geometry, found {available}. "
                    "Use --cart-supervision silhouette to keep the LiDAR returns intact."
                )
            if not np.isfinite(frame).all() or abs(frame).max() > 0.8:
                raise ValueError("Invalid cart anchor cloud")
            self.stats.update(
                anchor_count=self.n,
                median_reprojection_px=float(np.median(err)),
                anchors_m=centers.tolist(),
                radii_m=radii.tolist(),
            )
            # Replace a deterministic subset of the interpolated points only.
            actors.xyz[self.block][-self.n :] = frame
            actors.rgb[self.block][-self.n :] = 0.17
            actors.radius[self.block][-self.n :] = math.log(0.009)
            self.anchors = torch.as_tensor(actors.xyz[self.block], device="cuda").clone()
            self.limits = torch.full((self.count, 1), 0.070, device="cuda")
            self.limits[-self.n :] = 0.019
            self.trust = torch.full((self.count, 1), 0.105, device="cuda")
            self.trust[-self.n :] = 0.045

        # The image grid and the current actor-to-camera transform use the same slot order.
        start = self.projection().cpu().numpy()
        ref = np.stack(P) if not isinstance(P, np.ndarray) else P.copy()
        ref[:, :2] *= 0.5
        if not np.allclose(start, ref, atol=0.035, rtol=1e-4):
            raise ValueError(f"Cart projection mismatch {np.max(abs(start - ref))}")

    def projection(self):
        return self.K @ self.views.object_views[self.uids, self.item].mT[:, :3, :]

    @torch.no_grad()
    def step(self, params, step):
        x, scale, op, rot = [
            getattr(params, k)[self.block] for k in ("xyz", "scaling", "opacity", "rotation")
        ]
        if self.use_mask:
            with torch.enable_grad():
                a, b, c = [v.detach().requires_grad_(True) for v in (x, scale, op)]
                pred = project_alpha(a, b, rot.detach(), c, self.projection().detach())
                loss = contour_loss(pred, self.target)
                gx, gs, go = torch.autograd.grad(loss, (a, b, c))
            if not torch.isfinite(
                torch.cat([loss.reshape(1), gx.flatten(), gs.flatten(), go.flatten()])
            ).all():
                raise FloatingPointError("Nonfinite cart loss or gradients")
            # Bounded descent. The image optimizer continues to own Adam moments.
            x.add_(-0.0025 * gx / (gx.norm(dim=1, keepdim=True) + 0.006))
            scale.add_(-0.040 * gs / (gs.abs() + 0.00012))
            op.add_(-0.080 * go / (go.abs() + 0.00009))
            self.stats["losses"].append([step, float(loss)])
        if self.use_geo:
            delta = x - self.anchors
            weight = (self.trust / delta.norm(dim=1, keepdim=True).clamp_min(1.0e-7)).clamp_max(1.0)
            weight *= 0.978
            weight[-self.n :] *= 0.94
            x.copy_(self.anchors + weight * delta)
            scale.copy_(torch.minimum(scale, self.limits.log()))
            # Guard the observed thin structures against background streaks.
            scale[-self.n :].clamp_min_(math.log(0.0012))
        if self.max_scale is not None:
            scale.clamp_max_(math.log(self.max_scale))
        self.stats["updates"] += 1

    def report(self, params):
        if self.use_geo:
            x = params.xyz[self.block]
            self.stats["max_anchor_error_m"] = float(
                (x[-self.n :] - self.anchors[-self.n :]).norm(dim=1).max()
            )
            self.stats["max_scale_m"] = float(params.scaling[self.block].exp().max())
        if self.use_mask and not all(math.isfinite(v) for t, v in self.stats["losses"]):
            raise ValueError("Nonfinite cart silhouette loss")
        return self.stats
