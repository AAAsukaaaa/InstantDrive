"""One process, one shared CUDA state and one model per scene."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .checkpoint import snapshot, write_json
from .engine import prepare_render_state, prepare_training_state
from .engine.model import BasicPointCloud, GaussianModel
from .engine.schedule import training_schedule
from .input_cache import prepared_inputs
from .motion import Actors
from .profiles import MIB, optimizer, scene_budget, use_packed_rgb
from .seeds import prepared_seeds
from .views import Views


def train(args, start_wall, *, retained=None):
    out = args.output
    folder = args.cache
    torch.cuda.reset_peak_memory_stats()
    (meta, cameras, points, initial_rgb), input_cache, targets, entry = prepared_inputs(args)
    scene_budget(args, meta)
    args.pack_rgb = use_packed_rgb(args, meta)
    inputs_ready = time.perf_counter()
    (meta, static_xyz, static_rgb), seed_cache = prepared_seeds(meta, points, initial_rgb, entry)
    del points, initial_rgb
    torch.cuda.empty_cache()
    write_json(out / "scene.json", meta)
    if not meta["human_masks"]:
        args.human_weight = args.dynamic
    actors = Actors(folder, meta, args.knots, args.axes)
    opt = optimizer(args)
    write_json(
        out / "settings.json",
        {
            "instantgs": vars(opt),
            "joint": {
                k: str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()
                if k not in ("cache", "smpl_model")
            },
        },
    )
    seed = meta["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    schedule = training_schedule(opt)
    n = actors.count
    xyz = np.concatenate([actors.xyz, static_xyz])
    colors = np.concatenate([actors.rgb, static_rgb.astype(np.float32) / 255.0])
    if len(xyz) > args.capacity // 2:
        raise ValueError(
            f"Initial cloud exceeds {args.capacity // 2:,} Gaussians. Choose a larger profile."
        )
    bbox = np.array(meta["aabb"])
    extent = float(np.max(bbox[1] - bbox[0]) * 0.55)
    views = Views(args, meta, schedule, actors, cameras, targets)
    cart = None
    if getattr(args, "cart_supervision", None):
        from .cart import Cart

        cart = Cart(args, actors, views, meta)
        xyz[:n] = actors.xyz
        colors[:n] = actors.rgb
    del targets
    torch.cuda.empty_cache()
    print(
        "Loaded cameras",
        len(views.cameras),
        "dynamic views",
        len(views.dynamic),
        "elapsed",
        time.perf_counter() - start_wall,
    )
    g = GaussianModel()
    g.create_from_pcd(BasicPointCloud(xyz, colors), extent, opt.pcd_init_opacity)
    actors.init_gaussians(g.gaussian_parameters)
    max_actor_scale = getattr(args, "max_actor_scale", None)
    if max_actor_scale is not None:
        # Initialization also covers actors that never contribute a gradient.
        g.gaussian_parameters.scaling[:n].clamp_max_(float(np.log(max_actor_scale)))
    g.setup_training(opt, schedule, xyz, opt.initial_capacity)
    if not torch.allclose(g.get_xyz[:n], torch.tensor(actors.xyz, device="cuda"), atol=1e-5):
        raise RuntimeError("Actor prefix changed during initialization")
    scene = SimpleNamespace(
        gaussians=g,
        train_cameras=views,
        cameras_extent=extent,
        background=torch.zeros(3, device="cuda"),
        bg_color=(0.0, 0.0, 0.0),
    )
    state = prepare_training_state(scene, opt, schedule)
    if args.warmup == 0 and (
        views.coverage["warmup_views"] or views.coverage["views_with_all_native_pixels"] != meta["images"]
    ):
        raise RuntimeError("Incomplete native training grid")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    start = time.perf_counter()
    print("Joint training ready after", round(start - start_wall, 3), "s")
    min_free = torch.cuda.mem_get_info()[0]
    max_extra = 0
    max_count = len(g.get_xyz)
    # Keep the short queue on lower-memory display cards. Servers can submit
    # larger groups without changing camera order or the optimizer schedule.
    desktop_profile = args.profile in ("quality8", "fast960", "turbo960")
    desktop_window = 32 if args.total_mib <= 12288 and desktop_profile else 128
    checkpoints = set(schedule.density_iterations)
    checkpoints.update(range(1000, opt.iterations, 1000))
    checkpoints.update((1, 200, 400, 600, 800, opt.iterations - 1))
    if args.profile != "quality":
        checkpoints.update(range(desktop_window, opt.iterations, desktop_window))
    first = 1
    for step in sorted(i for i in checkpoints if 1 <= i < opt.iterations):
        state.train_range(first, step)
        first = step + 1
        if cart is not None and step % 500 == 0:
            cart.step(g.gaussian_parameters, step)
        if step in schedule.density_iterations:
            state.densify_and_prune(step)
            if views.groups is not None:
                views.groups.zero_()
            if args.profile in ("quality8", "fast960", "turbo960") and step in (400, 700, 1000, 1600, 1900):
                torch.cuda.empty_cache()
            max_count = max(max_count, len(g.get_xyz))
            if max_count > args.capacity // 2:
                raise RuntimeError("Exceeded point budget")
        if args.profile != "quality" and step % desktop_window == 0:
            # Bound the queued GPU work on a desktop that also drives a display.
            torch.cuda.synchronize()
        if step % 1000 == 0 or step == args.steps or step in (1, 200, 400, 600, 800):
            torch.cuda.synchronize()
            min_free = min(min_free, torch.cuda.mem_get_info()[0])
            max_extra = max(max_extra, state.state_buffer_bytes)
            counters = views.counters[:4].tolist()
            if step % 2000 == 0 or step == args.steps or step == 1:
                print(
                    f"Step {step}/{args.steps} | {len(g.get_xyz):,} points | "
                    f"{time.perf_counter() - start:.2f} s | {min_free / MIB:.0f} MiB min free",
                    flush=True,
                )
            if counters[2] or not torch.isfinite(views.variables).all().item():
                raise FloatingPointError("Nonfinite CUDA state")
    state.finalize_training()
    if cart is not None:
        cart.step(g.gaussian_parameters, args.steps)
    torch.cuda.synchronize()
    end = time.perf_counter()
    counts = views.counters.cpu().numpy()
    if not (np.isfinite(views.diag.cpu().numpy()).all() and views.diag[1].item() > 0):
        raise RuntimeError("No usable LiDAR supervision or invalid CUDA diagnostics")
    if counts[1] != args.steps or counts[2] != 0 or not np.array_equal(counts[8:], views.counts):
        raise RuntimeError(
            f"GPU commits, sampling log or finite check failed {counts[:8]} {counts[8:].sum()} / {views.counts.sum()}"
        )
    if args.static_bounds == 2 and counts[5]:
        raise RuntimeError(f"Static bounds rejected {counts[5]} visible Gaussians")
    count = counts[8:].reshape(-1, len(meta["cameras"]))
    report = {
        "profile": args.profile,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "steps": args.steps,
        "scene": str(meta["source"]),
        "input_points": len(xyz),
        "total_points": len(g.get_xyz),
        "static_points": len(g.get_xyz) - n,
        "camera_counts": count.sum(0).tolist(),
        "distinct_views": int((count > 0).sum()),
        "total_samples": int(count.sum()),
        "min_samples": int(count.min()),
        "max_samples": int(count.max()),
        "dynamic_samples": int(views.counts[views.dynamic].sum()),
        "sh_degree": int(g.active_sh_degree),
        "training_sec": end - start,
        "setup_sec": start - inputs_ready,
        "startup_and_input_sec": inputs_ready - start_wall,
        "structure_sec": state.structure_tensor_time_sec,
        "sampled_depth": views.diag[:2].tolist(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    report.update(
        frames=meta["frames"],
        camera_count=len(meta["cameras"]),
        dataset=meta.get("dataset", "waymo"),
        training_width=args.width,
        pixel_sampling=views.coverage,
        desktop_sync_interval=desktop_window if args.profile != "quality" else None,
        target_rgb_bytes=views.rgb_bytes,
        raw_rgb_bytes=views.raw_rgb_bytes,
        packed_frames=views.packed_frames,
        rgb_storage=(
            "raw"
            if not views.packed_frames
            else "packed"
            if views.packed_frames == meta["images"]
            else "mixed"
        ),
        checked_rgb_frames=views.checked_frames,
        target_mask_bytes=views.bits.numel(),
        target_ray_bytes=views.rays.numel() * 4,
        tracked_by_class=dict(Counter(t["kind"] for t in actors.tracks)),
        tracked_by_model=dict(Counter(t["node"] for t in actors.tracks)),
        actor_points=n,
        appearance_slots=len(views.temporal_rgb) if views.temporal_rgb is not None else 0,
        dense_appearance_slots=views.tint_knots * n,
        appearance_optimizer_bytes=views.tint_optimizer_bytes,
        static_bounds=args.static_bounds,
        memory_limited=getattr(args, "memory_limited", False),
        peak_points=max_count,
        point_limit=args.capacity // 2,
        all_views=meta["images"],
        unobserved_tracks=len(meta["unobserved"]),
        preparation_sec=meta["preparation_seconds"],
        input_cache=input_cache,
        seed_cache=seed_cache,
        seed_selection_sec=meta["seed_selection_sec"],
        free_mib_at_start=args.free_mib,
        device_total_mib=args.total_mib,
        min_free_mib=min_free // MIB,
        peak_reserved_mib=round(torch.cuda.max_memory_reserved() / MIB, 2),
        max_sampled_driver_buffers_mib=round(max_extra / MIB, 2),
        updates_verified=int(counts[1]),
        direct_rgb_updates=int(counts[3]),
        spatial_loss_updates=int(counts[1] - counts[3]),
        group_probes=int(counts[4]),
        group_false=int(counts[5]),
        finite_faults=int(counts[2]),
        max_warp_m=float(actors.field[..., :3].abs().max()) if actors.warps else 0.0,
    )
    if max_actor_scale is not None:
        measured = float(g.gaussian_parameters.scaling[:n].max().exp())
        if not np.isfinite(measured) or measured > max_actor_scale * 1.00001:
            raise RuntimeError("Dynamic Gaussian scale exceeded the configured limit")
        report.update(actor_scale_override_m=max_actor_scale, max_actor_scale_m=measured)
    state.release_buffers()
    g.release_training_storage()
    del state
    if cart is not None:
        report["cart_supervision"] = cart.report(g.gaussian_parameters)
    if views.joint_report is not None:
        report["joint_gain"] = views.joint_report
    if views.body_residual is not None:
        delta = views.body_residual
        lengths = torch.linalg.vector_norm(delta[..., :3], dim=-1)
        active = delta[..., 3] > 0
        report["smpl_residual"] = {
            "knots": len(delta),
            "updated_vertex_knots": int(active.sum()),
            "max_m": float(lengths.max()),
            "mean_updated_m": float(lengths.sum() / active.sum().clamp_min(1)),
        }
        if views.residual_plan is not None:
            report["smpl_residual"]["plan"] = views.residual_plan.cpu().tolist()
            report["smpl_residual"]["body_ids"] = actors.body["ids"]
        if float(lengths.max()) > 0.18001:
            raise RuntimeError("SMPL residual exceeded its displacement limit")
    report["model_bytes"] = snapshot(
        out / "model.pt", meta, scene, views, actors, opt.compact_box_mult, retained=retained
    )
    report.update(export_sec=time.perf_counter() - end, wall_sec=time.perf_counter() - start_wall)
    write_json(out / "train.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)
    if args.verify:
        # Outside the training timer. Compare against a fresh model load later.
        render = prepare_render_state(scene, opt.compact_box_mult, fp16_image=True)
        predictions = {}
        for cam in views.cameras:
            if cam.uid // len(meta["cameras"]) in (0, meta["frames"] // 2, meta["frames"] - 1):
                predictions[str(cam.uid)] = render.render(cam).cpu().numpy()
        np.savez(out / "reference.npz", **predictions)
    return report
