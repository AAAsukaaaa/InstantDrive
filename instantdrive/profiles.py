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
PROFILES["turbo960"] = dict(PROFILES["fast960"], support_radius=6)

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
# Selected from track density and free memory, never from a scene ID.
TURBO_BUDGET = {
    "open": {
        "sh_period": 4,
        "sh_gain": 1.7,
        "cutover": 2750,
        "densify": 2250,
        "compact_box": 0.738,
        "prune_opacity": 0.08,
        "capacity": 3470000,
        "initial_capacity": 1600000,
        "points": 906000,
        "sky_size": 560,
        "sh_cycle_start": 2580,
        "transmittance_stop": 0.00241,
        "filter_variance": 0.216,
        "tint_knots": 124,
        "tint_lr": 0.014,
        "rays": 348,
        "human_weight": 12,
        "camera_lr": 0.00075,
        "affine_lr": 0.0057,
        "sky_lr": 0.028,
        "side_every": 8,
        "actor_scale_limit": 0.35,
        "depth_weight": 0.0165,
    },
    "busy": {
        "points": 572000,
        "capacity": 1870000,
        "initial_capacity": 935000,
        "voxel": 0.04,
        "sh_period": 6,
        "sh_gain": 1.78,
        "sh_cycle_start": 1500,
        "cutover": 1060,
        "densify": 1510,
        "prune_opacity": 0.194,
        "compact_box": 0.666,
        "dynamic": 4.8,
        "human_weight": 12,
        "object_lr": 0.00165,
        "field_lr": 0.00125,
        "matte_weight": 0.008,
        "rays": 225,
        "transmittance_stop": 0.0028,
        "filter_variance": 0.215,
        "support_weight": 1.3,
        "tint_knots": 127,
        "tint_lr": 0.0152,
        "separate_until": 32900,
        "mix_every": 8,
        "actor_period": 3,
        "actor_scale_limit": 0,
        "camera_lr": 0.000325,
        "affine_lr": 0.0036,
        "side_every": 13,
    },
}
TURBO_OPT = {
    "open": {
        "dssim_every": 6,
        "direct_from": 2800,
        "direct_gain": 1.27,
        "feature_rest_lr": 0.00224,
        "feature_lr": 0.0109,
        "lambda_l2": 14.5,
        "lambda_dssim": 0.58,
        "position_lr_init": 0.000021,
        "opacity_lr": 0.057,
        "direct_contrast": 0.4,
    },
    "busy": {
        "feature_lr": 0.0135,
        "feature_rest_lr": 0.00291,
        "opacity_lr": 0.073,
        "lambda_dssim": 0.48,
        "lambda_l2": 15.5,
        "position_lr_init": 0.0000185,
        "dssim_every": 6,
        "direct_from": 2220,
        "direct_gain": 1.34,
        "sh_degree_iterations": [165, 360, 830],
        "direct_contrast": 0.1,
    },
}

# Optional latency-oriented delta. Preserve all views, native pixels and
# actor caps, with a smaller static budget and lower SH update frequency.
SPEED_BUDGET = {
    "open": {
        "sh_period": 6,
        "sh_gain": 1.84,
        "cutover": 2190,
        "densify": 2200,
        "compact_box": 0.66,
        "prune_opacity": 0.099,
        "capacity": 2880000,
        "initial_capacity": 1390000,
        "points": 834000,
        "sky_size": 536,
        "sh_cycle_start": 2230,
        "transmittance_stop": 0.00331,
        "filter_variance": 0.218,
        "rays": 270,
        "camera_lr": 0.00077,
        "affine_lr": 0.0056,
        "side_every": 9,
        "voxel": 0.04,
    },
    "busy": {
        "points": 532000,
        "capacity": 1620000,
        "initial_capacity": 810000,
        "voxel": 0.042,
        "sh_period": 8,
        "sh_gain": 1.95,
        "sh_cycle_start": 1430,
        "cutover": 940,
        "densify": 1430,
        "prune_opacity": 0.226,
        "rays": 181,
        "transmittance_stop": 0.00338,
        "actor_period": 4,
        "camera_lr": 0.00029,
        "affine_lr": 0.00315,
        "side_every": 11,
        "sky_size": 471,
    },
}
SPEED_OPT = {
    "open": {
        "dssim_every": 8,
        "direct_from": 2210,
        "direct_gain": 1.236,
        "feature_rest_lr": 0.00214,
        "lambda_l2": 14.65,
        "direct_contrast": 0.43,
    },
    "busy": {
        "lambda_dssim": 0.5,
        "lambda_l2": 14.8,
        "dssim_every": 7,
        "direct_from": 1850,
        "direct_gain": 1.32,
        "direct_contrast": 0.09,
    },
}

COMMON = {
    "actor_scale_limit": 0.0,
    "sh_period": 1,
    "sh_cycle_start": 0,
    "sh_gain": 1.0,
    "separate_until": 0,
    "mix_every": 0,
    "actor_period": 1,
    "tint_knots": 0,
    "tint_lr": 0.004,
    "support_radius": 0,
    "filter_variance": 0.3,
    "support_weight": 2.0,
    "transmittance_stop": 1.0 / 8192,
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
    turbo = getattr(args, "profile", None) == "turbo960"
    open_threshold = 5500 if turbo else 5300
    if actor_points < 32_000 and len(meta["tracks"]) <= 8 and args.free_mib >= open_threshold:
        mode = "open"
        vars(args).update(OPEN_BUDGET)
    if turbo:
        vars(args).update(TURBO_BUDGET[mode])
        if getattr(args, "speed_priority", False):
            vars(args).update(SPEED_BUDGET[mode])
        # Keep even a fully visible track table under 18M RGB entries.
        # Each entry uses three float4 values on the GPU including Adam.
        args.tint_knots = min(args.tint_knots, 18_000_000 // max(1, actor_points))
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
    if selected == "turbo960" and free < 5100:
        raise ValueError("turbo960 needs at least 5100 MiB of free VRAM")
    if selected == "fast960" and free < 4600:
        raise ValueError(f"{selected} needs at least 4600 MiB of free VRAM")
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
    mode = getattr(args, "budget_mode", "default")
    rates = OPTIMIZATION[mode]
    if getattr(args, "profile", None) == "turbo960":
        rates = {**rates, **TURBO_OPT[mode]}
        if getattr(args, "speed_priority", False):
            rates.update(SPEED_OPT[mode])
    options = []
    for key, value in rates.items():
        options.append("--" + key)
        options.extend(map(str, value if isinstance(value, (list, tuple)) else [value]))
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
            *options,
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
