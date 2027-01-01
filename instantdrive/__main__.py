"""Command-line entry point for InstantDrive."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from time import perf_counter

from .profiles import PROFILES, configure


def _editing(cmd, *, motion=False):
    group = cmd if motion else cmd.add_mutually_exclusive_group()
    if not motion:
        group.add_argument("--static-only", action="store_true", help="Hide all tracked actors")
        group.add_argument("--dynamic-only", action="store_true", help="All active actors over black")
        cmd.add_argument("--static-edits", type=Path, help="JSON brush operations on the static Gaussians")
    group.add_argument(
        "--only", type=int, nargs="+", default=[], metavar="ID", help="Include only these actor IDs"
    )
    cmd.add_argument(
        "--changes", type=Path, help="Apply a changes.json from the editor to its input layers"
    )
    cmd.add_argument("--hide", type=int, nargs="+", default=[], metavar="ID")
    cmd.add_argument(
        "--move",
        action="append",
        nargs=4,
        default=[],
        metavar=("ID", "DX", "DY", "DZ"),
        help="Add a world-space offset in metres to one actor, repeatable",
    )
    cmd.add_argument(
        "--yaw",
        action="append",
        nargs=2,
        default=[],
        metavar=("ID", "DEGREES"),
        help="Rotate one actor around world +Z at its own origin, repeatable",
    )


def _changes(args):
    return {
        k: getattr(args, k)
        for k in ("static_only", "dynamic_only", "only", "hide", "move", "yaw", "static_edits", "changes")
        if hasattr(args, k)
    }


def _actor_scale(value):
    limit = float(value)
    if not 0.001 <= limit <= 1000:
        raise argparse.ArgumentTypeError("Actor scale must be between 0.001 and 1000 metres")
    return limit


def parser():
    cli = argparse.ArgumentParser(
        prog="instantdrive", description="Joint CUDA reconstruction of Waymo and nuScenes driving scenes."
    )
    commands = cli.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build the packaged CUDA backend ahead of time")
    build.add_argument("--verbose", action="store_true")
    build.add_argument("--rebuild", action="store_true")
    build.add_argument(
        "--arch", metavar="M.m", help="Build for a specific CUDA capability without probing a GPU, e.g. 8.9"
    )
    prep = commands.add_parser("preprocess", help="Convert raw Waymo or nuScenes to a trainable scene")
    prep.add_argument("dataset", choices=("waymo", "nuscenes"))
    prep.add_argument("--data", type=Path, required=True, help="A TFRecord or an extracted nuScenes root")
    prep.add_argument("--version", choices=("v1.0-mini", "v1.0-trainval"), default="v1.0-mini")
    prep.add_argument("--scene", required=True, help="Numeric Waymo ID, scene-0061 or all for nuScenes")
    prep.add_argument("--output", "-o", type=Path, required=True, help="Parent directory for new scenes")
    prep.add_argument("--segformer", type=Path, required=True, help="Cityscapes SegFormer-B5 .pth")
    prep.add_argument(
        "--hmr2", type=Path, help="Estimate moving pedestrians with a local 4DHumans HMR2 ViT-H checkpoint"
    )
    prep.add_argument("--pose-batch", type=int, default=32, help="Maximum people per HMR2 CUDA batch")
    prep.add_argument(
        "--include-pushables",
        action="store_true",
        help="Retain movable pushable/pullable tracks in nuScenes",
    )
    prep.add_argument(
        "--mask-width", type=int, help="Segmentation width, multiple of 32 (Waymo 1280, nuScenes 960)"
    )
    prep.add_argument(
        "--holdout-every",
        type=int,
        default=0,
        metavar="N",
        help="Reserve every Nth interior timestamp before preprocessing (0 disables)",
    )
    prep.add_argument(
        "--holdout-offset",
        type=int,
        metavar="K",
        help="Original zero-based frame index modulo N to reserve (default N // 2)",
    )
    prep.add_argument("--batch", type=int, default=12, help="Maximum number of images per CUDA batch")
    prep.add_argument("--workers", type=int, default=12)
    fit = commands.add_parser("train", help="Fit one scene and write an inference checkpoint")
    fit.add_argument("--data", type=Path, required=True, help="Processed dataset root or scene folder")
    fit.add_argument("--scene", help="Scene ID when --data points at a dataset root")
    fit.add_argument("--output", "-o", type=Path, required=True, help="New run directory")
    fit.add_argument("--profile", choices=["auto", *PROFILES], default="auto")
    fit.add_argument(
        "--rgb-storage",
        choices=("auto", "packed", "raw"),
        default="auto",
        help="turbo960 targets. Use lossless packing on low-memory GPUs or keep raw uint8 to avoid decoding each step",
    )
    fit.add_argument(
        "--speed-priority",
        action="store_true",
        help="For turbo960, reduce static point count and update SH less frequently while retaining all pixels, steps and tracks",
    )
    fit.add_argument(
        "--full-resolution",
        action="store_true",
        help="Use the profile's target width from the first update, skipping reduced-resolution warmup",
    )
    fit.add_argument("--steps", type=int, help="Override the optimizer update count (>=1600)")
    fit.add_argument(
        "--max-actor-scale",
        type=_actor_scale,
        metavar="METRES",
        help="Override the per-axis standard deviation limit on moving Gaussians during training",
    )
    fit.add_argument("--workers", type=int, help="CPU image and point cloud workers")
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument(
        "--input-cache", type=Path, help="Opt-in private cache for repeat fits on unchanged inputs"
    )
    fit.add_argument("--decode", choices=("fast", "pil", "area"), default="fast")
    fit.add_argument(
        "--smpl-model",
        type=Path,
        help="Optional trusted neutral SMPL .pkl. Also loads trusted humanpose/smpl.pkl.",
    )
    fit.add_argument(
        "--smpl-residual-knots",
        type=int,
        default=0,
        help="Enable learned post-skinning XYZ offsets, 2..128 time knots (0 disables)",
    )
    fit.add_argument(
        "--joint-confidence",
        action="store_true",
        help="Scale per-vertex temporal penalties by observation quality and joint motion",
    )
    fit.add_argument(
        "--cart-supervision",
        choices=["geometry", "silhouette", "both"],
        help="Apply annotated rigid cart constraints during training",
    )
    fit.add_argument(
        "--cart-labels", type=Path, help="Local cart observations JSON (default SCENE/cart_labels.json)"
    )
    fit.add_argument(
        "--smpl-adaptive",
        action="store_true",
        help="Adapt temporal support per body and smooth local offsets in CUDA",
    )
    fit.add_argument("--residual-velocity", type=float, default=0.0015)
    fit.add_argument("--residual-acceleration", type=float, default=0.0005)
    fit.add_argument(
        "--rigid-accessories",
        action="store_true",
        help="Densify nearby LiDAR samples of independently tracked pushables",
    )
    fit.add_argument(
        "--verify",
        action="store_true",
        help="Save renders from three timestamps for an independent reload test",
    )
    fit.add_argument(
        "--layers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also export editable 3DGS layers (default for turbo960)",
    )
    split = commands.add_parser(
        "export-layers", help="Split a checkpoint into editable 3DGS and motion files"
    )
    split.add_argument("model", type=Path, help="model.pt or run directory")
    split.add_argument("--output", "-o", type=Path, required=True, help="New layer folder")
    split.add_argument("--frame", type=int, help="Timestamp for the dynamic.ply preview")
    motion = commands.add_parser(
        "export-motion", help="Bake dynamic world-space 3DGS PLY files and a per-frame track index"
    )
    motion.add_argument("model", type=Path, help="Layer folder or layers.json")
    motion.add_argument("--output", "-o", type=Path, required=True, help="New sequence folder")
    motion.add_argument(
        "--frames", type=int, nargs="+", help="Zero-based frames (default all, may use several GB)"
    )
    _editing(motion, motion=True)
    edit = commands.add_parser("edit", help="Open a local CUDA preview and edit tracks interactively")
    edit.add_argument("model", type=Path, help="Layer folder or layers.json")
    edit.add_argument("--output", "-o", type=Path, help="Parent folder for new scene copies")
    edit.add_argument("--frame", type=int, help="Initial frame")
    edit.add_argument("--camera", type=int, choices=range(6))
    edit.add_argument("--changes", type=Path, help="Open an editable changes.json on its source layers")
    edit.add_argument("--actor", type=int, help="Initially selected track ID")
    road = commands.add_parser("estimate-road", help="Optional road estimate in a separate editable scene")
    road.add_argument("model", type=Path, help="Unmoved, unhidden checkpoint or layers")
    road.add_argument("--actor", type=int, required=True, help="ID of a vehicle on a flat road")
    road.add_argument("--frame", type=int, required=True)
    road.add_argument("--camera", type=int, choices=range(6), default=0)
    road.add_argument(
        "--output", "-o", type=Path, required=True, help="New directory for the estimated copy"
    )
    compose = commands.add_parser("compose", help="Build a standalone model.pt from edited layers")
    compose.add_argument("model", type=Path, help="Layer folder or layers.json")
    compose.add_argument("--output", "-o", type=Path, required=True, help="New directory")
    compose.add_argument("--frame", type=int, help="Also bake dynamic.ply at this timestamp")
    _editing(compose)
    draw = commands.add_parser(
        "render", help="Render or evaluate a trained model without the source projects"
    )
    draw.add_argument("model", type=Path, help="model.pt, run directory or editable layer folder")
    _editing(draw)
    draw.add_argument("--output", "-o", type=Path, required=True)
    draw.add_argument("--camera", type=int, nargs="+", choices=range(6), default=[0])
    draw.add_argument("--frames", type=int, nargs="+", help="Frame IDs, default is the full sequence")
    draw.add_argument("--width", type=int, help="Render width, preserving aspect ratio")
    draw.add_argument(
        "--offset", type=float, default=0.0, help="Signed lateral rig shift in metres, positive right"
    )
    draw.add_argument("--fps", type=float, help="Override the scene frame rate")
    draw.add_argument("--images", action="store_true", help="Write PNG files")
    draw.add_argument("--no-video", action="store_true", help="Disable MP4 export")
    draw.add_argument(
        "--evaluate", type=Path, help="Processed dataset root or scene directory for original-view PSNR"
    )
    draw.add_argument(
        "--detailed-metrics",
        action="store_true",
        help="Add static and human PSNR, luminance SSIM and frame_metrics.csv to --evaluate",
    )
    check = commands.add_parser("verify", help="Check reload fidelity against train --verify")
    check.add_argument("model", type=Path)
    return cli


def main():
    start = perf_counter()
    args = parser().parse_args()
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"
    if args.command == "preprocess":
        from .preprocess import run

        run(args, start)
        return
    from .build import load

    if args.command == "build":
        backend = load(args.verbose, args.rebuild, arch=args.arch)
        print(f"InstantDrive backend ready in {perf_counter() - start:.2f} s at {backend.__file__}")
        return
    if args.command == "export-layers":
        from .layers import export_layers

        export_layers(args.model, args.output, args.frame)
        return
    if args.command == "export-motion":
        from .layers import export_motion

        export_motion(args.model, args.output, args.frames, **_changes(args))
        return
    if args.command == "estimate-road":
        from .road import estimate

        estimate(args)
        return
    if args.command == "edit":
        from .editor import open_editor

        open_editor(args)
        return
    if args.command == "compose":
        from .layers import compose_layers, save_composition

        save_composition(compose_layers(args.model, **_changes(args)), args.output, args.frame)
        return
    if args.command == "train":
        from .waymo import resolve_scene

        args.input = resolve_scene(args.data, args.scene)
        args.output = args.output.expanduser().resolve()
        if args.output.is_relative_to(args.input):
            raise ValueError("Choose an output directory outside the dataset scene")
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise FileExistsError(f"Refusing to overwrite a nonempty run directory: {args.output}")
        if args.smpl_model:
            args.smpl_model = args.smpl_model.resolve(strict=True)
        if args.smpl_residual_knots and (not args.smpl_model or not 2 <= args.smpl_residual_knots <= 128):
            raise ValueError("SMPL residuals require --smpl-model and 2..128 temporal knots")
        if args.joint_confidence and not args.smpl_adaptive:
            raise ValueError("--joint-confidence needs --smpl-adaptive")
        if args.cart_supervision and not args.rigid_accessories:
            raise ValueError("--cart-supervision needs --rigid-accessories")
        if args.cart_labels and not args.cart_supervision:
            raise ValueError("--cart-labels needs --cart-supervision")
        if args.cart_supervision:
            args.cart_labels = (args.cart_labels or args.input / "cart_labels.json").expanduser().resolve()
            if not args.cart_labels.is_file():
                raise FileNotFoundError(
                    f"Supply --cart-labels with registered cart observations: {args.cart_labels}"
                )
        if not 0 <= args.residual_velocity <= 0.05 or not 0 <= args.residual_acceleration <= 0.02:
            raise ValueError("Expected residual velocity 0..0.05 and acceleration 0..0.02")
        if not args.smpl_adaptive and (
            args.residual_velocity != 0.0015 or args.residual_acceleration != 0.0005
        ):
            raise ValueError("--residual-velocity and --residual-acceleration need --smpl-adaptive")
        if args.smpl_adaptive and not args.smpl_residual_knots:
            raise ValueError("Adaptive residuals require a positive --smpl-residual-knots cap")
        if args.rigid_accessories and args.input_cache:
            raise ValueError("Use uncached LiDAR for independent accessory initialization")
        if args.input_cache:
            args.input_cache = args.input_cache.expanduser().resolve()
            if args.smpl_model:
                raise ValueError("Input cache is available only without a licensed body prior.")
            if args.input_cache.is_relative_to(args.input) or args.input_cache.is_relative_to(args.output):
                raise ValueError("Choose a cache directory outside both the scene and the run directory.")
        if args.workers is not None and args.workers < 1:
            raise ValueError("--workers must be positive")
        if args.speed_priority and args.profile != "turbo960":
            raise ValueError("--speed-priority needs --profile turbo960")
        if args.rgb_storage != "auto" and args.profile != "turbo960":
            raise ValueError("--rgb-storage packed or raw needs --profile turbo960")
        configure(args)
        if args.layers is None:
            args.layers = args.profile == "turbo960"
        load()
        from .train import train

        args.output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="inputs-", dir=args.output) as temp:
            args.cache = Path(temp)
            retained = {} if args.layers else None
            report = train(args, start, retained=retained)
        if args.layers:
            from .checkpoint import write_json
            from .layers import export_layers

            # Both model.pt and reference.npz are closed. Layer export is
            # CPU-only. Give unused CUDA blocks back to the desktop before
            # an independent verifier starts reading the checkpoint.
            if args.verify and args.profile == "turbo960":
                import torch

                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info()
                print(f"Reference views ready, free MiB = {free // (1 << 20)}", flush=True)
            layers = export_layers(retained, args.output / "layers")
            del retained
            report.update(
                layers_export_sec=layers["export_sec"], wall_with_layers_sec=perf_counter() - start
            )
            write_json(args.output / "train.json", report)
    else:
        if args.model.is_dir():
            layer = args.model / "layers.json"
            args.model = layer if layer.is_file() else args.model / "model.pt"
        args.model = args.model.resolve(strict=True)
        if args.command == "render":
            if args.model.name == "layers.json":
                from .layers import compose_layers

                args.model = compose_layers(args.model, **_changes(args))
            elif any(_changes(args).values()):
                raise ValueError("Pass an exported layer folder to render with edits")
        from .render import render, verify

        if args.command == "verify":
            verify(args.model)
        else:
            render(args)


if __name__ == "__main__":
    main()
