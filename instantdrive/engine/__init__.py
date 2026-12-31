# Derived from InstantGS (Apache-2.0). Modified for InstantDrive.
import torch

from ..build import load

# Importing the optimizer parser and schedule should also work on a CPU host.
# Resolve native types only when a renderer or a training state actually needs one.
_NATIVE = {
    "ActiveShDegree",
    "Camera",
    "GaussianParameters",
    "RenderState",
    "TrainingState",
    "camera_upload",
    "gaussian_model",
}


def __getattr__(name):
    if name == "backend":
        return load()
    if name in _NATIVE:
        return getattr(load(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


C1 = 0.01**2
C2 = 0.03**2


def prepare_training_state(scene, opt, schedule):
    gaussians = scene.gaussians
    plan = schedule.compile(opt, scene.cameras_extent)
    camera_batches = scene.train_cameras.sample_camera_batches(schedule, opt.iterations)
    return load().TrainingState.prepare(
        gaussians.training_storage,
        gaussians.active_sh_degree_ref,
        scene.background,
        scene.bg_color,
        scene.cameras_extent,
        opt,
        plan,
        torch.initial_seed(),
        C1,
        C2,
        *camera_batches,
    )


def prepare_render_state(scene, compact_box_mult, fp16_image=False):
    gaussians = scene.gaussians
    return load().RenderState(
        gaussians.gaussian_parameters,
        scene.background,
        compact_box_mult,
        gaussians.active_sh_degree,
        scene.cameras_extent,
        fp16_image=fp16_image,
    )
