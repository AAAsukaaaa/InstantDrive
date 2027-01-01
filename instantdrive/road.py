"""Optional road-plane estimate behind a single long-occluded vehicle.

Only for preview copies of a level road. No observation is claimed for unseen
paint or objects. No source images, optimizer state or checkpoint are modified.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import ply
from .checkpoint import Renderer, validate, write_json
from .layers import compose_layers, export_layers, load_model, save_composition
from .static_edits import SH_C0


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _plane(xyz, center, base, bottom):
    """Fit z = a(x-cx) + b(y-cy) + c around the tracked contact point."""
    region = np.linalg.norm(xyz[:, :2] - base[:2], axis=1) < 19
    near = xyz[region]
    mat = np.column_stack([near[:, :2] - center[:2], np.ones(len(near))])
    coef = np.array([0.0, 0.0, bottom])
    for margin in (0.32, 0.20, 0.125, 0.095):
        good = np.abs(mat @ coef - near[:, 2]) < margin
        if good.sum() < 100:
            raise ValueError("Too few road samples near this vehicle")
        coef, _, rank, _ = np.linalg.lstsq(mat[good], near[good, 2], rcond=None)
        if rank < 3 or np.linalg.norm(coef[:2]) > 0.19 or center[2] - coef[2] < 0.4:
            raise ValueError("Ground is too steep or poorly constrained")
    return coef


def _intersect(center, K, view, plane):
    normal = np.array([-plane[0], -plane[1], 1.0])
    matrix = np.linalg.inv(K).T @ view.T

    def trace(u, v):
        rays = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], axis=-1) @ matrix
        d = (plane[2] - center[2]) / np.minimum(-1.0e-6, rays @ normal)
        return center + rays * d[..., None], d

    return trace


def _coverage(renderer, t, frame, camera, actor, K, trace):
    """Keep road that was visible at other times. Test in the world frame."""
    w, h = renderer.shapes[camera]
    valid = t["valid"]
    renderer.update_tracks(t["poses"], torch.zeros_like(valid))
    ref = renderer.render(frame, camera).permute(1, 2, 0).cpu().numpy()
    one = torch.zeros_like(valid)
    one[:, actor] = valid[:, actor]
    renderer.update_tracks(t["poses"], one, objects_only=True)
    renderer.params.dc.fill_(0.5 / SH_C0)
    renderer.params.sh_rest.zero_()
    renderer._affine.zero_()
    if renderer._tint is not None:
        renderer._tint.zero_()
    alpha = renderer.render(frame, camera)[0].cpu().numpy()
    body = cv2.morphologyEx((alpha > 0.72).astype(np.uint8), cv2.MORPH_CLOSE, _disk(9))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, _disk(4))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(body)
    body = (stats[lab, cv2.CC_STAT_AREA] > 120) & (lab != 0)
    y, x = np.mgrid[:h, :w]
    floor, distance = trace(x, y)
    support = (distance < 45) & (distance > 2.4)
    mask = (cv2.dilate(body.astype(np.uint8), _disk(8)) > 0) & support
    if mask.sum() < 600:
        raise ValueError("Vehicle is too small or outside the selected road view")
    n = len(valid)
    samples = np.unique(
        np.r_[
            np.linspace(0, n - 1, min(13, n), dtype=int),
            np.arange(max(0, n - 12), n, 2),
            np.arange(0, min(12, n), 2),
            frame,
        ]
    )
    renderer.update_tracks(t["poses"], valid, objects_only=True)
    my, mx = np.where(mask)
    coords = floor[my, mx].astype(np.float32)
    seen = np.zeros(len(my), np.int32)
    reject = None
    for i in samples:
        v0 = t["view"][i * renderer.num_cameras + camera].numpy()
        cp = t["center"][i * renderer.num_cameras + camera].numpy()
        uv = ((coords - cp) @ v0[:3, :3]) @ K.T
        z = uv[:, 2]
        u, v = np.floor(uv[:, :2] / np.maximum(0.01, z[:, None])).astype(int).T
        ok = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1) & (z > 2)
        if not ok.any():
            continue
        alpha = renderer.render(int(i), camera)[0].cpu().numpy()
        block = cv2.dilate((alpha > 0.59).astype(np.uint8), _disk(1)) > 0
        seen[ok] += ~block[v[ok], u[ok]]
        if i == frame:
            reject = cv2.dilate((alpha > 0.35).astype("uint8"), _disk(11)) > 0
    missing = np.zeros_like(mask, dtype=np.uint8)
    # A single fleeting glimpse through a transparent edge is not a reliable
    # observation of the road surface. Require independent samples.
    missing[my, mx] = seen < min(3, max(1, len(samples) // 6))
    missing = cv2.morphologyEx(missing, cv2.MORPH_CLOSE, _disk(9))
    # A strip at the sensor edge with no later observations can be the
    # foreground immediately under the camera. Leave that road untouched.
    _, lab, stats, _ = cv2.connectedComponentsWithStats(missing)
    _left, top, width, height, num = stats.T
    keep = (num > 180) & ~((top + height >= h - 2) & (height * 3 < width))
    keep[0] = False
    area = (cv2.dilate(keep[lab].astype(np.uint8), _disk(12)) > 0) & support
    if area.sum() < 400:
        raise ValueError("No substantial, persistently occluded road in this view")
    return ref, area, distance, samples.tolist(), reject


# Search adjacent ground strips for matching contrast around the occlusion.
def _texture(mask, ref, distance, K, reject):
    if reject is None:
        raise ValueError("No reliable camera footprint to sample the road")
    h, w = mask.shape
    core = cv2.dilate(mask.astype("uint8"), _disk(5)).astype(bool)
    # Neighbouring vehicles may cover the source texture permanently too.
    allowed = (distance < 53) & (distance > 2.5) & ~core & ~reject
    chroma = np.ptp(ref, axis=2)
    allowed &= (chroma < 0.17) & (ref.mean(2) < 0.82)
    offer = cv2.dilate(core.astype("uint8"), _disk(42)).astype(bool) & allowed
    gray = ref.mean(2)

    # Estimate slow lighting changes using only confident samples.
    def smooth(sig):
        ok = allowed.astype(np.float32)
        z = cv2.GaussianBlur(ok, (0, 0), sig[0], sigmaY=sig[1])
        t = cv2.GaussianBlur(np.where(allowed[:, :, None], ref, 0.0), (0, 0), sig[0], sigmaY=sig[1])
        return t / np.maximum(z[:, :, None], 0.000001)

    illum = smooth((65, 32))
    blurred = smooth((24, 16))
    contrast = gray - blurred.mean(2)
    # The local horizontal axis is tangent to the road; vary its small slope.
    metric = K[0, 0] / np.maximum(distance, 2.0)
    ys, xs = np.where(offer)
    if len(xs) < 300:
        raise ValueError("Insufficient visible ground near mask")
    use = np.arange(0, len(xs), max(1, len(xs) // 4500))
    ys, xs = ys[use], xs[use]
    sy, sx = np.where(core)

    def shifts(x, y, offset, slope):
        dx = metric[y, x] * offset
        xr = (x + dx).round().astype(int)
        yr = (y + dx * slope).round().astype(int)
        xr = xr.clip(0, w - 1)
        yr = yr.clip(0, h - 1)
        return xr, yr

    dst = np.zeros_like(ref)
    counts = np.zeros_like(gray)
    offsets = []
    for sign in (-1, 1):
        best = None
        target = contrast[ys, xs]
        for d0 in np.arange(1.0, 4.91, 0.055):
            for slope in np.arange(-0.032, 0.033, 0.004):
                xx, yy = shifts(xs, ys, sign * d0, slope)
                ok = allowed[yy, xx] & (xx > 0) & (xx < w - 1) & (yy < h - 1)
                if ok.sum() < max(40, len(xs) // 10):
                    continue
                t = target[ok]
                z = contrast[yy[ok], xx[ok]]
                a = t.clip(-0.065, 0.1)
                b = z.clip(-0.065, 0.1)
                corr = (a * b).sum() / (1e-6 + np.sqrt((a * a).sum() * (b * b).sum()))
                score = corr + 0.22 * ok.mean() - 0.012 * d0
                if best is None or score > best[0]:
                    best = score, d0 * sign, slope
        if best is None:
            continue
        score, dx, slope = best
        offsets.append([float(dx), float(slope), float(score)])
        for multi in (1, 2, 3):
            xx, yy = shifts(sx, sy, dx * multi, slope)
            ok = allowed[yy, xx] & (xx > 2) & (xx < w - 3) & (yy < h - 3)
            weight = (0.72 + max(0, score)) ** 2 / multi**2
            values = (ref[yy, xx] - blurred[yy, xx]) / np.maximum(0.16, blurred[yy, xx]) ** 0.75
            dst[sy, sx] += np.where(ok[:, None], values * weight, 0)
            counts[sy, sx] += ok * weight
    text = dst / np.maximum(counts[:, :, None], 0.000001)
    # Restrict borrowed markings to fit the colour of the local asphalt.
    # Avoid copying the colour of lane-side objects and isolated highlights.
    # Copy strong markings only where several nearby columns show a
    # consistent horizontal edge. A diagonal line confined to one lane
    # should not repeat all the way across an unseen vehicle footprint.
    strip = cv2.GaussianBlur(gray, (5, 5), 1.1)
    across = np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3)) * 0.125
    along = np.abs(cv2.Sobel(strip, cv2.CV_32F, 1, 0, ksize=3)) * 0.125
    across = cv2.dilate(np.clip((across - along) / 0.027, 0, 1), np.ones((5, 1), np.uint8))
    valid = cv2.erode(allowed.astype("uint8"), _disk(4))
    conf = np.sum(across * valid, axis=1) / np.maximum(1, np.sum(valid, axis=1))
    conf = np.clip((conf - 0.425) / 0.245, 0, 1).astype("float32")
    conf = cv2.GaussianBlur(cv2.dilate(conf[:, None], np.ones((27, 1), np.uint8)), (1, 23), 4).reshape(
        h, 1, 1
    )
    text = conf * text + (1 - conf) * np.clip(text * 0.12, -0.012, 0.012)
    mono = text.mean(2, keepdims=True)
    text = mono * 0.90 + text * 0.10
    shade = illum.clip(0.045, 0.9)
    estimate = shade + np.maximum(0.16, shade) ** 0.75 * text.clip(-0.22, 0.36)
    blend = np.minimum(cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5) / 11.0, 1.0)[:, :, None]
    return (1.0 - blend) * ref + blend * estimate, offsets


def _surface(trace, mask, color, affine, distance):
    """Anisotropic 3D ellipsoids tangent to the fitted plane. No view-space card."""
    area = (cv2.dilate(mask.astype(np.uint8), _disk(3)) > 0) & (distance < 45) & (distance > 2.4)
    sy, sx = np.where(area)
    stride = 2 if len(sy) > 100000 else 1
    select = (sy % stride == 0) & (sx % stride == 0)
    sy, sx = sy[select], sx[select]
    xyz = trace(sx, sy)[0]
    du = (trace(sx + 0.2, sy)[0] - xyz) / 0.2
    dv = (trace(sx, sy + 0.2)[0] - xyz) / 0.2
    cov = du[:, :, None] * du[:, None, :] + dv[:, :, None] * dv[:, None, :]
    values, V = np.linalg.eigh(cov)
    V[:, :, 0] *= np.sign(np.linalg.det(V))[:, None]
    axes = np.clip(np.sqrt(np.maximum(values, 0.0)) * stride * 0.85, 0.002, 0.78)
    axes[:, 0] = 0.0035
    patch = np.zeros((len(sy), ply.WIDTH), np.float32)
    patch[:, :3] = xyz
    aff = affine.reshape(3, 4)
    goal = (color[sy, sx] - aff[:, 3]) @ np.linalg.inv(np.eye(3) + aff[:, :3]).T
    patch[:, 6:9] = (goal.clip(0, 1) - 0.5) / SH_C0
    patch[:, 54] = 4.8
    patch[:, 55:58] = np.log(axes)
    patch[:, 58:62] = Rotation.from_matrix(V).as_quat()[:, [3, 0, 1, 2]]
    if not np.isfinite(patch).all():
        raise ValueError("Ground estimate was not finite")
    return patch


def _append(state, drop, patch):
    """Append only to the static suffix. Preserve the actor prefix and exact SH."""
    offset = state["offsets"][-1]
    t = state["tensors"].copy()
    n = len(t["xyz"])
    for key, section in ply.FIELDS.items():
        value = torch.from_numpy(patch[:, section].copy())
        if key == "dc":
            value = value[:, None]
        t[key] = torch.cat([t[key], value])
    t["opacity"][offset:n][torch.from_numpy(drop)] = -24.0
    # SH blocks are shared across 32 points. Repack the incomplete last
    # block with its original exponents, preserving all visible bytes.
    start = n // 32 * 32
    packed = t["sh_rest"].numpy()
    rest = np.zeros((len(patch) + n - start, 45), np.float32)
    table = np.zeros(((len(rest) + 31) // 32, 64), np.int8)
    if start < n:
        rest[: n - start] = ply.unpack(packed, start, n)
        table[0] = ply.sh_layout(packed[start:])[0][0]
    tail = ply.pack(rest, (table, np.zeros((1, ply.VALUES), np.int8)))
    t["sh_rest"] = torch.cat([t["sh_rest"][:start], torch.from_numpy(tail)])
    result = {**state, "tensors": t}
    validate(result)
    return result


def estimate(args):
    """Build an independent editable copy for previewing the selected road edit."""
    cv2.setNumThreads(1)
    path = Path(args.model)
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new directory, {output} already exists")
    state = (
        compose_layers(path)
        if path.name == "layers.json" or (path / "layers.json").is_file()
        else load_model(path)
    )
    frame, camera = args.frame, args.camera
    if not 0 <= camera < len(state["cameras"]):
        raise ValueError("Selected camera is outside this scene")
    if not 0 <= frame < state["frames"]:
        raise ValueError("Frame outside scene")
    ids = [row["id"] for row in state["tracks"]]
    if args.actor not in ids:
        raise ValueError("Unknown vehicle ID")
    j = ids.index(args.actor)
    t = state["tensors"]
    if state["tracks"][j]["kind"] != "Vehicle" or not t["valid"][frame, j]:
        raise ValueError("Select a visible vehicle before moving or hiding it")
    if "appearance_poses" in t and not torch.equal(t["appearance_poses"][:, j], t["poses"][:, j]):
        raise ValueError("Run the estimate on the original vehicle trajectory")
    uid = frame * len(state["cameras"]) + camera
    K = np.asarray(state["cameras"][camera]["K"])
    center = t["center"][uid].numpy()
    view = t["view"][uid, :3, :3].numpy()
    base = t["poses"][frame, j, :3, 3].numpy()
    xyz = t["xyz"][state["offsets"][-1] :].numpy()
    plane = _plane(xyz, center, base, float(base[2]) - 1.0 / float(t["inv_height"][j]))
    trace = _intersect(center, K, view, plane)
    ref, mask, distance, frames, reject = _coverage(Renderer(state), t, frame, camera, j, K, trace)
    h, w = mask.shape
    projected = ((xyz - center) @ view) @ K.T
    depth = projected[:, 2]
    u, v = np.floor(projected[:, :2] / np.maximum(0.001, depth[:, None])).astype(np.int64).T
    drop = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (depth > 0.2) & (depth < 52)
    drop[drop] = mask[v[drop], u[drop]]
    color, shifts = _texture(mask, ref, distance, K, reject)
    patch = _surface(trace, mask, color, t["affine"][uid].numpy(), distance)
    copy = _append(state, drop, patch)
    report = {
        "actor": args.actor,
        "frame": frame,
        "camera": camera,
        "estimation": "Assumed locally planar road. Texture extrapolated from nearby static Gaussians.",
        "test_frames": frames,
        "plane_relative_to_camera_xy": plane.tolist(),
        "strip_shifts": shifts,
        "suppressed_static": int(drop.sum()),
        "added_static": len(patch),
        "affected_rays": int(mask.sum()),
    }
    copy["road_estimates"] = [*state.get("road_estimates", []), report]
    save_composition(copy, output)
    write_json(output / "estimate.json", report)
    ply.write_ply(output / "surface.ply", len(patch), [patch])
    export_layers(output, output / "layers", frame)
    print("Estimated road copy ready. Hide or move the selected actor in its layers.")
