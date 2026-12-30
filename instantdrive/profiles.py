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
PROFILES["quality8"] = dict(
    PROFILES["quality"], capacity=4_000_000, initial_capacity=1_600_000, workers=12, sky_size=512
)

PROFILES["fast960"] = dict(
    PROFILES["quality8"],
    points=596000,
    voxel=0.042,
    capacity=1760000,
    initial_capacity=880000,
    vehicle_cap=2848,
    deform_cap=1440,
    adaptive_vehicles=True,
    warmup=0,
    cutover=1050,
    densify=1660,
    rays=416,
    sky_size=480,
    matte_rays=12288,
    compact_box=0.64,
    prune_opacity=0.176,
    growth_prune=0.16,
    grad_threshold=0.00049,
    dynamic=5.6,
    human_weight=14.8,
    scene_budget=True,
)
# Static-dominated scenes can spend more of the same time budget on background detail.
OPEN_BUDGET = {
    "points": 840000,
    "voxel": 0.04,
    "capacity": 2780000,
    "initial_capacity": 1270000,
    "cutover": 2330,
    "densify": 2260,
    "rays": 520,
    "sky_size": 528,
    "compact_box": 0.668,
    "prune_opacity": 0.105,
    "growth_prune": 0.13,
    "grad_threshold": 0.00046,
    "dynamic": 4.8,
    "human_weight": 12.0,
}

# Parameters are passed through the regular optimizer parser and recorded in settings.json.
OPTIMIZATION = {
    "default": {
        "feature_lr": 0.0082,
        "feature_rest_lr": 0.00155,
        "position_lr_init": 0.000019,
        "position_lr_final": 0.00000055,
        "scaling_lr_init": 0.012,
        "scaling_lr_final": 0.00125,
        "opacity_lr": 0.05,
        "lambda_l2": 9.0,
        "lambda_dssim": 0.55,
    },
    "open": {
        "feature_lr": 0.012,
        "feature_rest_lr": 0.00245,
        "position_lr_init": 0.000022,
        "position_lr_final": 4.5e-7,
        "scaling_lr_init": 0.0135,
        "scaling_lr_final": 0.00112,
        "opacity_lr": 0.062,
        "lambda_l2": 11,
        "lambda_dssim": 0.5,
    },
    "busy": {
        "feature_lr": 0.014,
        "feature_rest_lr": 0.0027,
        "position_lr_init": 0.00002,
        "position_lr_final": 3.5e-7,
        "scaling_lr_init": 0.014,
        "scaling_lr_final": 0.00125,
        "opacity_lr": 0.074,
        "lambda_l2": 12.5,
        "lambda_dssim": 0.51,
    },
}
COMMON = {
    "adaptive_vehicles": False,
    "warmup": 649,
    "compact_box": 0.88,
    "prune_opacity": 0.033,
    "growth_prune": 0.115,
    "grad_threshold": 0.0005,
    "scene_budget": False,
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


def scene_budget(args, meta):
    """Select once before seeding. Never time out or skip an optimizer update."""
    actor_points = sum(t["points"] for t in meta["tracks"])
    if not args.scene_budget:
        return
    mode = "busy"
    if actor_points < 32_000 and len(meta["tracks"]) <= 8 and args.free_mib >= 5300:
        mode = "open"
        vars(args).update(OPEN_BUDGET)
    args.budget_mode = mode
    available = args.capacity // 2 - actor_points
    if available < 1000:
        raise ValueError("Too many actor points for the selected profile")
    meta["seed_points"] = min(args.points, available)
    meta["voxel_m"] = args.voxel
    print("Point budget", mode, args.capacity // 2, "including", actor_points, "actor points", flush=True)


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
    if selected == "quality8" and free < 5700:
        raise ValueError("quality8 needs at least 5700 MiB of free VRAM")
    if selected == "fast960" and free < 4600:
        raise ValueError("fast960 needs at least 4600 MiB of free VRAM")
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
    rates = OPTIMIZATION[getattr(args, "budget_mode", "default")]
    return config(
        n,
        [
            "--batch_sizes",
            str(args.batch),
            str(args.late_batch),
            "--batch_size_until_iter",
            str(min(args.cutover, n - 1)),
            "--res_downscales",
            *(["2"] if args.warmup else []),
            "--res_downscale_until_iter",
            *([str(args.warmup + 1)] if args.warmup else []),
            "--compact_box_mult",
            str(args.compact_box),
            *[value for key, x in rates.items() for value in ("--" + key, str(x))],
            "--densify_until_iter",
            str(min(n - 1, args.densify)),
            "--prune_iterations",
            *map(str, prune),
            "--prune_min_opacity",
            str(args.prune_opacity),
            "--lambda_opacity_entropy",
            ".0005",
            "--adam_beta1",
            ".78",
            "--adam_beta2",
            ".99",
            "--optimizer_prune_fraction",
            str(args.growth_prune),
            "--densify_grad_abs_threshold",
            str(args.grad_threshold),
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
