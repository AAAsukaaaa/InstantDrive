"""Five-camera profiles. All profiles use all timestamps and all cameras."""

import os
import subprocess

MIB = 1 << 20

# Width at the three forward cameras. Height follows each camera's aspect ratio.
PROFILES = {
    "quality": {
        "steps": 41400,
        "width": 960,
        "points": 900000,
        "voxel": 0.040,
        "vehicle_cap": 6600,
        "deform_cap": 1792,
        "capacity": 7_200_000,
        "initial_capacity": 2_400_000,
        "sky_size": 768,
        "cutover": 10900,
        "densify": 1660,
        "rays": 1536,
        "batch": 2,
        "matte_rays": 24576,
        "workers": 32,
    },
    "laptop": {
        "steps": 16000,
        "width": 640,
        "points": 300000,
        "voxel": 0.075,
        "vehicle_cap": 2400,
        "deform_cap": 1024,
        "capacity": 2_100_000,
        "initial_capacity": 720000,
        "sky_size": 384,
        "cutover": 3150,
        "densify": 1050,
        "rays": 1024,
        "batch": 2,
        "matte_rays": 8192,
        "workers": 8,
    },
    "compact": {
        "steps": 10000,
        "width": 480,
        "points": 185000,
        "voxel": 0.095,
        "vehicle_cap": 1600,
        "deform_cap": 768,
        "capacity": 1_280_000,
        "initial_capacity": 440000,
        "sky_size": 256,
        "cutover": 1700,
        "densify": 850,
        "rays": 768,
        "batch": 1,
        "matte_rays": 4096,
        "workers": 6,
    },
}
COMMON = {
    "late_batch": 1,
    "extra_every": 0,
    "edge_every": 79,
    "side_every": 13,
    "stratified": True,
    "depth_weight": 0.027,
    "mask_weight": 0.2,
    "matte_weight": 0.005,
    "dynamic": 4.8,
    "sky_lr": 0.016,
    "affine_lr": 0.0016,
    "camera_lr": 0.00024,
    "object_lr": 0.00125,
    "field_lr": 0.00142,
    "joint_lr": 0.00215,
    "knots": 65,
    "axes": 3,
    "human_weight": 12.0,
}


def choose_profile(free_mib):
    if free_mib >= 13312:
        return "quality"
    if free_mib >= 5000:
        return "laptop"
    if free_mib >= 3100:
        return "compact"
    raise RuntimeError(f"Only {free_mib} MiB available. Free GPU memory before training.")


def available_mib():
    import torch

    free, total = torch.cuda.mem_get_info()
    # WDDM may report a different budget than the board's remaining memory.
    # Respect the smaller value to keep space for the desktop.
    available = free // MIB
    try:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        out = subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        available = min(available, int(out.strip()))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return available, total // MIB


def configure(args):
    free, total = available_mib()
    selected = choose_profile(free) if args.profile == "auto" else args.profile
    if selected == "quality" and free < 12000:
        raise ValueError("Quality needs at least 12,000 MiB free. Use --profile auto or laptop.")
    settings = dict(COMMON, **PROFILES[selected])
    for name in ("steps", "workers"):
        if getattr(args, name) is not None:
            settings[name] = getattr(args, name)
    settings["workers"] = max(1, min(settings["workers"], os.cpu_count() or 1))
    if settings["steps"] < 1600:
        raise ValueError("--steps must be at least 1600 to cover the five-camera schedule")
    settings["scale"] = settings["width"] / 1920
    vars(args).update(settings)
    args.profile = selected
    args.free_mib, args.total_mib = free, total
    print(
        f"Profile {selected}, {args.width}px training width, {args.steps} steps, "
        f"{free}/{total} MiB available",
        flush=True,
    )


def optimizer(args):
    from .engine.options import config

    n = args.steps
    prune = [i for i in (400, 700, 1000, 1300, 1600, 1900, 3000, 5000, 8000, 12000, 17500, 23000) if i < n]
    return config(
        n,
        [
            "--batch_sizes",
            str(args.batch),
            str(args.late_batch),
            "--batch_size_until_iter",
            str(min(args.cutover, n - 1)),
            "--res_downscales",
            "2",
            "--res_downscale_until_iter",
            "650",
            "--compact_box_mult",
            ".88",
            "--position_lr_init",
            ".000019",
            "--position_lr_final",
            ".00000055",
            "--densify_until_iter",
            str(min(n - 1, args.densify)),
            "--prune_iterations",
            *map(str, prune),
            "--prune_min_opacity",
            ".033",
            "--feature_lr",
            ".0082",
            "--feature_rest_lr",
            ".00155",
            "--scaling_lr_init",
            ".012",
            "--scaling_lr_final",
            ".00125",
            "--lambda_l2",
            "9",
            "--lambda_dssim",
            ".55",
            "--lambda_opacity_entropy",
            ".0005",
            "--adam_beta1",
            ".78",
            "--adam_beta2",
            ".99",
            "--optimizer_prune_fraction",
            ".115",
            "--rotation_lr_init",
            ".005",
            "--rotation_lr_final",
            ".00085",
            "--freq_stats_interval",
            "10",
            "--prune_ratio_threshold",
            "1.",
            "--initial_capacity",
            str(args.initial_capacity),
        ],
    )
