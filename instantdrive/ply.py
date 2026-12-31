"""Binary 3DGS PLY and InstantDrive's block-floating spherical harmonics.

The optimizer shares one exponent per 32 consecutive Gaussians, coefficient
and channel. Track boundaries need not be aligned. Always unpack before
splitting, then pack after reassembly. No CUDA build is needed for editing.
"""

from __future__ import annotations

import sys

import numpy as np

COLUMNS = (
    "x",
    "y",
    "z",
    "nx",
    "ny",
    "nz",
    *(f"f_dc_{j}" for j in range(3)),
    *(f"f_rest_{j}" for j in range(45)),
    "opacity",
    *(f"scale_{j}" for j in range(3)),
    *(f"rot_{j}" for j in range(4)),
)
WIDTH = len(COLUMNS)
FIELDS = {
    "xyz": slice(0, 3),
    "dc": slice(6, 9),
    "opacity": slice(54, 55),
    "scaling": slice(55, 58),
    "rotation": slice(58, 62),
}
REST = slice(9, 54)
BLOCK = 32
VALUES = BLOCK * 45
RECORD = BLOCK * 47


def sh_layout(packed):
    records = packed.reshape(-1, RECORD)
    return records[:, VALUES:].copy(), records[-1:, :VALUES].copy()


def _exponents(table):
    return table[:, :60].reshape(-1, 15, 4)[:, :, :3]


def _rgb(records):
    values = records[:, :VALUES].reshape(-1, 15, 96)
    return values[:, :, :64].reshape(-1, 15, 32, 2), values[:, :, 64:]


def unpack(packed, start, end):
    """Read [start, end) into graphdeco channel-major f_rest columns."""
    if not 0 <= start <= end <= len(packed):
        raise ValueError("SH slice outside the padded point array")
    records = packed.reshape(-1, RECORD)[start // BLOCK : (end + 31) // BLOCK]
    rg, blue = _rgb(records)
    e = _exponents(records[:, VALUES:])
    result = np.empty((len(records), 32, 3, 15), np.float32)
    for k, src in enumerate((rg[..., 0], rg[..., 1], blue)):
        np.ldexp(src.astype(np.float32).transpose(0, 2, 1), e[:, None, :, k], out=result[:, :, k, :])
    i = start % BLOCK
    return result.reshape(-1, 45)[i : i + end - start]


def pack(rest, layout=None):
    """Preserve unchanged bytes, including padding, or locally requantize edited SH."""
    n = len(rest)
    if rest.shape != (n, 45) or not n:
        raise ValueError("Expected nonempty degree-three spherical harmonics")
    records = np.zeros(((n + 31) // BLOCK, RECORD), dtype=np.int8)
    if layout is not None:
        table, tail = layout
        if table.shape != records[:, VALUES:].shape or tail.shape != (1, VALUES):
            raise ValueError("Bad SH layout")
        records[:, VALUES:] = table
        records[-1:, :VALUES] = tail
    # Bound scratch space for multi-million point models.
    for row in range(0, len(records), 2048):
        chunk = records[row : row + 2048]
        e = _exponents(chunk[:, VALUES:])
        count = min(n - row * 32, len(chunk) * 32)
        values = np.zeros((len(chunk), 32, 3, 15), dtype=np.float32)
        values.reshape(-1, 45)[:count] = rest[row * 32 : row * 32 + count]
        rg, blue = _rgb(chunk)
        for k, dst in enumerate((rg[..., 0], rg[..., 1], blue)):
            x = values[:, :, k, :].transpose(0, 2, 1)
            peak = np.abs(x).max(2)
            new = np.maximum(-126, np.ceil(np.log2(np.maximum(peak / 127, np.float32(2**-126))))).astype(
                np.int16
            )
            if layout is not None:
                old = e[:, :, k].astype(np.int16)
                with np.errstate(over="ignore"):
                    scaled = np.ldexp(x, -old[:, :, None])
                exact = ((scaled >= -128) & (scaled <= 127) & (scaled == np.rint(scaled))).all(2)
                new = np.where(exact, old, new)
            e[:, :, k] = new
            quant = np.rint(np.ldexp(x, -new[:, :, None])).clip(-127, 127)
            if layout is not None:
                quant = np.where(exact[:, :, None], scaled, quant)
            if count % BLOCK and layout is not None:
                quant[-1, :, count % BLOCK :] = dst[-1, :, count % BLOCK :]
            dst[:] = quant
    return records.reshape(-1, 47)


def vertices(tensors, start, end):
    if not 0 <= start <= end <= len(tensors["xyz"]):
        raise ValueError("Vertex slice outside the point array")
    if start == end:
        return np.empty((0, WIDTH), dtype="<f4")
    # Training already loaded the compiled extension. Keep standalone
    # editing and export independent of CUDA and any compiler toolchain.
    native = getattr(sys.modules.get("_instantdrive"), "expand_ply", None)
    if native is not None:
        arrays = [tensors[key].numpy() for key in (*FIELDS, "sh_rest")]
        if all(a.flags.c_contiguous for a in arrays):
            arrays[1] = arrays[1].reshape(-1, 3)
            return native(*arrays, start, end)
    data = np.empty((end - start, WIDTH), dtype="<f4")
    data[:, 3:6] = 0.0
    for key, section in FIELDS.items():
        data[:, section] = tensors[key][start:end].numpy().reshape(end - start, -1)
    data[:, REST] = unpack(tensors["sh_rest"].numpy(), start, end)
    return data


def write_ply(path, count, chunks):
    """Write one or more batches without duplicating a large static layer in memory."""
    with path.open("xb") as fp:
        header = [
            "ply",
            "format binary_little_endian 1.0",
            "comment InstantDrive 3DGS",
            f"element vertex {count}",
            *(f"property float {key}" for key in COLUMNS),
            "end_header",
            "",
        ]
        fp.write("\n".join(header).encode("ascii"))
        written = 0
        for chunk in chunks:
            if chunk.ndim != 2 or chunk.shape[1] != WIDTH or not np.isfinite(chunk).all():
                raise ValueError(f"Invalid Gaussian data for {path}")
            if len(chunk):
                fp.write(memoryview(np.ascontiguousarray(chunk, dtype="<f4")).cast("B"))
            written += len(chunk)
        if written != count:
            raise ValueError(f"Expected {count} Gaussian vertices, wrote {written}")


def read_ply(path):
    """Allow reordered float properties and omitted normals, but never invent SH."""
    names, count = [], None
    with path.open("rb") as fp:
        if (
            fp.readline(128).strip() != b"ply"
            or fp.readline(128).strip() != b"format binary_little_endian 1.0"
        ):
            raise ValueError(f"{path} must be a binary little-endian 3DGS PLY")
        while fp.tell() < 65536:
            words = fp.readline(4096).decode("ascii").split()
            if words == ["end_header"]:
                break
            if words and words[0] in ("comment", "obj_info"):
                continue
            if count is None and len(words) == 3 and words[:2] == ["element", "vertex"]:
                count = int(words[2])
            elif len(words) == 3 and words[0] == "property" and words[1] in ("float", "float32"):
                names.append(words[2])
            else:
                raise ValueError(f"Unexpected PLY header in {path}")
        else:
            raise ValueError("Overlong PLY header")
        missing = set(COLUMNS).difference(names, ("nx", "ny", "nz"))
        if missing or len(names) != len(set(names)) or count is None or count < 0:
            raise ValueError(f"Missing or duplicated PLY columns in {path} {sorted(missing)}")
        if path.stat().st_size - fp.tell() != count * len(names) * 4:
            raise ValueError(f"Wrong PLY data length in {path}")
        raw = np.fromfile(fp, dtype="<f4", count=count * len(names)).reshape(count, len(names))
    if tuple(names) != COLUMNS:
        out = np.zeros((count, WIDTH), np.float32)
        for j, key in enumerate(COLUMNS):
            if key in names:
                out[:, j] = raw[:, names.index(key)]
        raw = out
    # A finite, strongly negative log scale is a thin axis. exp() may
    # underflow to zero, which the screen-space filter accommodates. Keep
    # these values intact in older models. Only large positive values risk
    # overflowing the covariance during projection.
    if not np.isfinite(raw).all() or np.any(raw[:, FIELDS["scaling"]] > 40):
        raise ValueError(f"Invalid values or log scales in {path}")
    if np.any(np.linalg.norm(raw[:, FIELDS["rotation"]], axis=1) < 1e-10):
        raise ValueError(f"Zero quaternion in {path}")
    return raw
