"""Render a model and optionally measure original-view RGB reconstruction."""

from __future__ import annotations

import csv
from time import perf_counter

import cv2
import numpy as np

from .checkpoint import Renderer, write_json
from .metrics import metrics, score


def verify(path):
    model = Renderer(path)
    errors = []
    with np.load(path.parent / "reference.npz", allow_pickle=False) as reference:
        nc = model.num_cameras
        expected = {str(nc * t + c) for t in (0, model.frames // 2, model.frames - 1) for c in range(nc)}
        if set(reference.files) != expected:
            raise ValueError("Missing verification images. Train with --verify.")
        for uid in sorted(expected, key=int):
            rgb = model.render(*divmod(int(uid), nc)).cpu().numpy()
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


def new_maps(camera, size, *, reference_root=None):
    """Use a common evaluation grid even if the model was trained at another width."""
    w, h = size
    k = np.array(camera["K"], np.float32)
    k[0] *= w / camera["width"]
    k[1] *= h / camera["height"]
    distortion = np.asarray(camera["distortion"], np.float32)
    if reference_root is not None and (w, h) != (camera["width"], camera["height"]):
        # Do not rescale already-rounded checkpoint intrinsics twice. Even a
        # one-ULP difference can change OpenCV's fixed-point interpolation bins.
        from PIL import Image

        from .waymo import calibration

        index = camera["id"]
        with Image.open(reference_root / "images" / f"000_{index}.jpg") as sensor:
            scale = w / sensor.width
        grid, reference_k, reference_d, _, _ = calibration(reference_root, index, scale)
        if (
            grid != (w, h)
            or not np.allclose(k, reference_k, rtol=2e-6, atol=1e-4)
            or not np.allclose(distortion, reference_d, rtol=2e-6, atol=1e-7)
        ):
            raise ValueError(f"Reference calibration differs from the checkpoint for camera {index}")
        k = reference_k
    return cv2.initUndistortRectifyMap(k, distortion, None, k, size, cv2.CV_16SC2)


def render(args):
    start = perf_counter()
    detailed = getattr(args, "detailed_metrics", False)
    if detailed and not args.evaluate:
        raise ValueError("--detailed-metrics requires --evaluate")
    if args.evaluate and args.offset != 0:
        raise ValueError("No shifted-view ground truth. Evaluate only at --offset 0.")
    if not np.isfinite(args.offset) or (
        args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0)
    ):
        raise ValueError("Expected finite offset and positive fps")
    if args.no_video and not (args.images or args.evaluate):
        raise ValueError("Request images, video or evaluation")
    cv2.setNumThreads(1)
    model = Renderer(args.model, args.width, args.offset, evaluate=args.evaluate)
    if not all(0 <= c < model.num_cameras for c in args.camera):
        raise ValueError(f"Valid camera IDs are 0..{model.num_cameras - 1}")
    fps = args.fps if args.fps is not None else model.info.get("fps", 10.0)
    frames = list(dict.fromkeys(args.frames)) if args.frames else list(range(model.frames))
    if min(frames) < 0 or max(frames) >= model.frames:
        raise ValueError(f"Valid frames are 0..{model.frames - 1}")
    root = model.reference_root
    out = args.output.resolve()
    if root and out.is_relative_to(root):
        raise ValueError("Save renders outside the evaluation scene")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "scene": model.info["scene"],
        "frames": frames,
        "offset_m": args.offset,
        "fps": fps,
        "cameras": {},
    }
    totals = np.zeros(8 if detailed else 4, dtype=np.float64)
    per_view = []
    for camera in dict.fromkeys(args.camera):
        w, h = size = model.shapes[camera]
        maps = new_maps(model.info["cameras"][camera], size, reference_root=root) if root else None
        writer = None
        stats = np.zeros_like(totals)
        if not args.no_video:
            path = out / f"cam_{camera}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h + (h % 2)))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open {path}. Try --images --no-video.")
        try:
            for f in frames:
                name = f"{f:03d}_{camera}"
                rgb = model.render(f, camera).permute(1, 2, 0).cpu().numpy()
                if not np.isfinite(rgb).all():
                    raise FloatingPointError(f"Non-finite image {name}")
                if root:
                    current = score(root, name, size, maps, rgb, detailed=detailed)
                    stats += current
                    if detailed:
                        per_view.append(
                            {"scene": model.info["scene"], "frame": f, "camera": camera, **metrics(current)}
                        )
                if not (args.images or writer):
                    continue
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
    if per_view:
        with (out / "frame_metrics.csv").open("w", encoding="utf-8", newline="") as f:
            csv_writer = csv.DictWriter(f, fieldnames=list(per_view[0]))
            csv_writer.writeheader()
            csv_writer.writerows(per_view)
    result["wall_sec"] = perf_counter() - start
    write_json(out / "render.json", result)
