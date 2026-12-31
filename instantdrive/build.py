"""Build the bundled CUDA extension once per source, ABI and architecture."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "csrc"
MODULE = "_instantdrive"


def _environment():
    # Keep ninja discoverable when using /path/to/venv/python directly.
    entries = [str(Path(sys.executable).parent), str(Path(sysconfig.get_path("scripts")))]
    if os.name == "nt":
        # Setuptools can query Visual Studio even outside a developer shell.
        os.environ.setdefault("VSLANG", "1033")
        if not os.environ.get("VCToolsInstallDir"):
            import setuptools  # noqa: F401
            from setuptools._distutils._msvccompiler import _get_vc_env

            tools = _get_vc_env("x64")
            os.environ.update({k.upper(): v for k, v in tools.items()})
        if os.environ.get("CUDA_PATH") and not os.environ.get("CUDA_HOME"):
            os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"]
    if os.environ.get("CUDA_HOME"):
        entries.insert(0, str(Path(os.environ["CUDA_HOME"]) / "bin"))
    os.environ["PATH"] = os.pathsep.join([*entries, os.environ.get("PATH", "")])
    os.environ.setdefault("MAX_JOBS", "3" if os.name == "nt" else "6")


def _target_arch(torch, requested):
    if requested is not None:
        if not re.fullmatch(r"[1-9][0-9]?\.[0-9]", requested) or int(requested.split(".")[0]) < 8:
            raise ValueError("Use a CUDA capability such as --arch 8.9 (minimum 8.0).")
        if not torch.version.cuda:
            raise RuntimeError("Building requires the CUDA version of PyTorch, even without a visible GPU.")
        os.environ["TORCH_CUDA_ARCH_LIST"] = requested
        return requested
    if not torch.cuda.is_available():
        raise RuntimeError("InstantDrive needs a CUDA-enabled PyTorch and an NVIDIA GPU.")
    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        raise RuntimeError("This backend needs compute capability 8.0 or newer.")
    return os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")


def load(verbose=False, rebuild=False, *, arch=None):
    if MODULE in sys.modules:
        return sys.modules[MODULE]
    import torch

    arch = _target_arch(torch, arch)
    sources = sorted(p for p in SOURCE.rglob("*") if p.suffix in (".h", ".cuh", ".cu", ".cpp"))
    if not sources:
        raise FileNotFoundError(f"CUDA sources missing in {SOURCE}")
    key = hashlib.sha256()
    key.update(
        repr(
            (
                sys.implementation.cache_tag,
                sys.platform,
                torch.__version__,
                torch.version.cuda,
                arch,
                torch._C._GLIBCXX_USE_CXX11_ABI,
            )
        ).encode()
    )
    for p in [Path(__file__), *sources]:
        key.update(p.relative_to(ROOT).as_posix().encode())
        key.update(p.read_bytes())
    folder = Path(os.environ.get("INSTANTDRIVE_BUILD_DIR", Path.home() / ".cache" / "instantdrive"))
    folder = (folder.expanduser() / key.hexdigest()[:16]).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    library = folder / (MODULE + (".pyd" if os.name == "nt" else ".so"))
    if library.exists() and not rebuild and not (folder / "lock").exists():
        spec = importlib.util.spec_from_file_location(MODULE, library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        _environment()
        from torch.utils.cpp_extension import CUDA_HOME
        from torch.utils.cpp_extension import load as compile_extension

        if not CUDA_HOME:
            raise RuntimeError("Set CUDA_HOME to a CUDA 12.8 toolkit that contains nvcc.")
        print(f"Building {MODULE} for {arch} in {folder}", flush=True)
        includes = [str(SOURCE)]
        for base in {sysconfig.get_path("purelib"), sysconfig.get_path("platlib")}:
            includes.extend(str(p) for p in sorted(Path(base).glob("nvidia/*/include")))
        flags = (
            ["/O2", "/EHsc", "/DNOMINMAX", "/bigobj", "/std:c++20", "/utf-8"]
            if os.name == "nt"
            else ["-O3", "-g0", "-ffp-contract=off"]
        )
        flags += [
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
        ]
        cuda_flags = ["-O3"]
        if os.name == "nt":
            cuda_flags += ["-DNOMINMAX", "-Xcompiler", "/bigobj"]
        files = [str(p) for p in sources if p.suffix in (".cu", ".cpp")]
        module = compile_extension(
            MODULE,
            files,
            build_directory=str(folder),
            extra_include_paths=includes,
            extra_cflags=flags,
            extra_cuda_cflags=cuda_flags,
            verbose=verbose,
        )
    sys.modules[MODULE] = module
    return module
