"""Render a model and optionally measure original-view RGB reconstruction."""

from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from .checkpoint import Renderer, write_json
from .waymo import mask_folder, read_pixels, resolve_scene


def verify(path):
    model = Renderer(path)
    errors = []
    with np.load(path.parent / "reference.npz", allow_pickle=False) as reference:
        expected = {str(5 * t + c) for t in (0, model.frames // 2, model.frames - 1) for c in range(5)}
        if set(reference.files) != expected:
            raise ValueError("Missing verification images. Train with --verify.")
        for uid in sorted(expected, key=int):
            rgb = model.render(*divmod(int(uid), 5)).cpu().numpy()
            delta = np.abs(rgb - np.clip(reference[uid].astype(np.float32), 0, 1))
            if not np.isfinite(delta).all() or rgb.std() < 1.0e-4:
                raise FloatingPointError(f"Bad image for view {uid}")
            errors.append({"uid": int(uid), "mae": float(delta.mean()), "peak": float(delta.max())})
    result = {
        "views": len(errors),
        "worst_view_mae": max(v["mae"] for v in errors),
        "peak_error": max(v["peak"] for v in errors),
        "details": errors,
    }
    result["passed"] = result["worst_view_mae"] < 1.0e-4
    write_json(path.parent / "verify.json", result)
    print(f"Reloaded {len(errors)} views, worst mean absolute RGB error {result['worst_view_mae']:.8f}")
    if not result["passed"]:
        raise RuntimeError("Reload disagrees with pre-save renders. See verify.json.")


def new_maps(camera, size):
    w, h = size
    k = np.array(camera["K"], np.float32)
    k[0] *= w / camera["width"]
    k[1] *= h / camera["height"]
    return cv2.initUndistortRectifyMap(
        k, np.array(camera["distortion"], np.float32), None, k, size, cv2.CV_16SC2
    )


def score(root, name, size, maps, rgb):
    jpg = read_pixels(root / "images" / (name + ".jpg"), cv2.IMREAD_COLOR)
    label = read_pixels(mask_folder(root) / "all" / (name + ".png"), cv2.IMREAD_GRAYSCALE)

    def remap(image):
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return cv2.remap(small, *maps, interpolation=cv2.INTER_LINEAR)

    target = remap(jpg)[:, :, ::-1].astype(np.float32) / 255
    dynamic = remap(label) > 0
    square = (rgb - target) ** 2
    return (
        float(square.sum(dtype=np.float64)),
        square.size,
        float(square[dynamic].sum(dtype=np.float64)),
        int(dynamic.sum() * 3),
    )


def metrics(totals):
    s, n, d, m = totals

    def psnr(error, count):
        return round(float(-10 * np.log10(max(error / count, 1.0e-12))), 4) if count else None

    return {
        "psnr": psnr(s, n),
        "dynamic_psnr": psnr(d, m),
        "pixels": int(n // 3),
        "dynamic_pixels": int(m // 3),
    }


def render(args):
    start = perf_counter()
    if args.evaluate and args.offset != 0:
        raise ValueError("No shifted-view ground truth. Evaluate only at --offset 0.")
    if args.fps <= 0 or not np.isfinite([args.fps, args.offset]).all():
        raise ValueError("Expected finite offset and positive fps")
    if args.no_video and not (args.images or args.evaluate):
        raise ValueError("Request images, video or evaluation")
    cv2.setNumThreads(1)
    model = Renderer(args.model, args.width, args.offset)
    frames = list(dict.fromkeys(args.frames)) if args.frames else list(range(model.frames))
    if min(frames) < 0 or max(frames) >= model.frames:
        raise ValueError(f"Valid frames are 0..{model.frames - 1}")
    root = resolve_scene(args.evaluate, model.info["scene"]) if args.evaluate else None
    out = args.output.resolve()
    if root and out.is_relative_to(root):
        raise ValueError("Save renders outside the evaluation scene")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    result = {"scene": model.info["scene"], "frames": frames, "offset_m": args.offset, "cameras": {}}
    totals = np.zeros(4, dtype=np.float64)
    for camera in dict.fromkeys(args.camera):
        w, h = size = model.shapes[camera]
        maps = new_maps(model.info["cameras"][camera], size) if root else None
        writer = None
        stats = np.zeros_like(totals)
        if not args.no_video:
            path = out / f"cam_{camera}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h + (h % 2)))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open {path}. Try --images --no-video.")
        try:
            for f in frames:
                name = f"{f:03d}_{camera}"
                rgb = model.render(f, camera).permute(1, 2, 0).cpu().numpy()
                if not np.isfinite(rgb).all():
                    raise FloatingPointError(f"Non-finite image {name}")
                if root:
                    stats += score(root, name, size, maps, rgb)
                bgr = np.ascontiguousarray(np.rint(rgb[:, :, ::-1] * 255).astype(np.uint8))
                if args.images:
                    ok, encoded = cv2.imencode(".png", bgr)
                    if not ok:
                        raise OSError(f"Cannot encode {name}")
                    encoded.tofile(out / (name + ".png"))
                if writer:
                    if h % 2:
                        bgr = cv2.copyMakeBorder(bgr, 0, 1, 0, 0, cv2.BORDER_REPLICATE)
                    writer.write(bgr)
        finally:
            if writer:
                writer.release()
        totals += stats
        item = {"width": w, "height": h, "count": len(frames)}
        if root:
            item.update(metrics(stats))
        result["cameras"][camera] = item
        print(f"Camera {camera} {item}", flush=True)
    if root:
        result["original_view"] = metrics(totals)
        print("Original-view reconstruction", result["original_view"])
    result["wall_sec"] = perf_counter() - start
    write_json(out / "render.json", result)
