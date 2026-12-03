"""Loading and saving point clouds: ``.npz``, ``.npy``, ``.bin`` (KITTI), ``.ply``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..types import PointCloud


def load_cloud(path: str | Path) -> PointCloud:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".npz"}:
        with np.load(path, allow_pickle=False) as data:
            if "xyz" in data:
                xyz = np.asarray(data["xyz"])
                # NpzFile has no .get(); membership is the portable check
                intensity = data["intensity"] if "intensity" in data else None  # noqa: SIM401
                labels = data["labels"] if "labels" in data else None  # noqa: SIM401
            else:
                key = data.files[0]
                xyz, intensity, labels = _split_array(data[key])
    elif suffix in {".npy"}:
        xyz, intensity, labels = _split_array(np.load(path, allow_pickle=False))
    elif suffix in {".bin"}:
        arr: np.ndarray = np.fromfile(path, dtype=np.float32)
        if arr.size % 4 == 0:
            arr = arr.reshape(-1, 4)
        else:
            arr = arr.reshape(-1, 3)
        xyz, intensity, labels = _split_array(arr)
    elif suffix in {".ply"}:
        xyz, intensity, labels = read_ply(path)
    else:
        raise ValueError(f"unsupported point cloud format {suffix!r}")
    return PointCloud(xyz=np.asarray(xyz, dtype=np.float32), intensity=intensity, labels=labels)


def save_cloud(path: str | Path, cloud: PointCloud) -> Path:
    path = Path(path)
    suffix = path.suffix.lower()
    arrays: dict[str, np.ndarray] = {"xyz": cloud.xyz}
    if cloud.intensity is not None:
        arrays["intensity"] = cloud.intensity
    if cloud.labels is not None:
        arrays["labels"] = cloud.labels
    if suffix == ".npz":
        np.savez_compressed(path, **arrays)  # type: ignore[arg-type]
    elif suffix == ".npy":
        np.save(path, cloud.as_array())
    elif suffix == ".bin":
        cloud.as_array().astype(np.float32).tofile(path)
    elif suffix == ".ply":
        write_ply(path, cloud)
    else:
        raise ValueError(f"unsupported point cloud format {suffix!r}")
    return path


def _split_array(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"expected (N, >=3) array, got {arr.shape}")
    xyz = arr[:, :3]
    intensity = arr[:, 3] if arr.shape[1] >= 4 else None
    labels = arr[:, 4].astype(np.uint8) if arr.shape[1] >= 5 else None
    return xyz, intensity, labels


_PLY_TYPES = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
}


def read_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Minimal PLY reader (ascii + binary little endian) for vertex clouds."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if end < 0:
        raise ValueError("not a PLY file: missing end_header")
    header = raw[: end + len(b"end_header")].decode("ascii", errors="ignore").splitlines()
    data_start = raw.find(b"\n", end) + 1
    fmt = "ascii"
    count = 0
    props: list[tuple[str, str]] = []
    in_vertex = False
    for line in header:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                count = int(parts[2])
        elif parts[0] == "property" and in_vertex and len(parts) >= 3:
            if parts[1] == "list":
                continue
            props.append((parts[2], parts[1]))

    names = [p[0] for p in props]
    values: np.ndarray
    if fmt == "ascii":
        values = np.fromstring(raw[data_start:].decode("ascii", errors="ignore"), sep=" ")
        values = values.reshape(count, len(props))
        columns = {name: values[:, i] for i, name in enumerate(names)}
    else:
        dtype = np.dtype([(name, _PLY_TYPES.get(kind, "<f4")) for name, kind in props])
        values = np.frombuffer(raw, dtype=dtype, count=count, offset=data_start)
        columns = {name: values[name] for name in names}  # type: ignore[call-overload]

    xyz = np.stack([columns["x"], columns["y"], columns["z"]], axis=1).astype(np.float32)
    intensity = None
    for key in ("intensity", "scalar_intensity", "i"):
        if key in columns:
            intensity = np.asarray(columns[key], dtype=np.float32)
            break
    labels = np.asarray(columns["label"], dtype=np.uint8) if "label" in columns else None
    return xyz, intensity, labels


def write_ply(path: str | Path, cloud: PointCloud, binary: bool = True) -> None:
    fields = [("x", "float"), ("y", "float"), ("z", "float")]
    if cloud.intensity is not None:
        fields.append(("intensity", "float"))
    if cloud.labels is not None:
        fields.append(("label", "uchar"))
    header = ["ply"]
    header.append("format binary_little_endian 1.0" if binary else "format ascii 1.0")
    header.append(f"element vertex {len(cloud)}")
    header.extend(f"property {kind} {name}" for name, kind in fields)
    header.append("end_header")
    columns = [cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.xyz[:, 2]]
    if cloud.intensity is not None:
        columns.append(cloud.intensity)
    if cloud.labels is not None:
        columns.append(cloud.labels)
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        if binary:
            dtype = np.dtype([(name, _PLY_TYPES[kind]) for name, kind in fields])
            records = np.empty(len(cloud), dtype=dtype)
            for name, col in zip([f[0] for f in fields], columns, strict=True):
                records[name] = col
            fh.write(records.tobytes())
        else:
            table = np.stack([np.asarray(c) for c in columns], axis=1)
            np.savetxt(fh, table, fmt="%.6f")


__all__ = ["load_cloud", "read_ply", "save_cloud", "write_ply"]
