"""Shared native/ZIP HDF5 access; preserve source camera decoding semantics.

Raw arrays retain their source channels; OpenCV-encoded frames decode to BGR.
Callers retain responsibility for their existing display/model conversion.
"""
from __future__ import annotations

from contextlib import contextmanager
import io
from pathlib import Path
import zipfile

from awam.execution.codec import DatasetContractError

import cv2
import h5py
import numpy as np

CAMERA_ALIASES = {
    "external_rgb": ("vision/cam_head/colors", "vision/cam_third_view/colors",
                     "observation/head_camera/rgb", "observation/front_camera/rgb"),
    "left_wrist_rgb": ("vision/cam_left_wrist/colors", "observation/left_camera/rgb"),
    "right_wrist_rgb": ("vision/cam_right_wrist/colors", "observation/right_camera/rgb"),
}


def source_bytes(reference: str) -> bytes:
    """Read a local file or an archive member."""
    archive, sep, member = reference.partition('::')
    path = Path(archive)
    if sep:
        with zipfile.ZipFile(path) as bundle:
            return bundle.read(member)
    return path.read_bytes()


@contextmanager
def open_native_hdf5(reference: str):
    archive, separator, member = str(reference).partition("::")
    if not separator:
        with h5py.File(archive, "r") as handle:
            yield handle
        return
    with zipfile.ZipFile(Path(archive)) as bundle:
        payload = io.BytesIO(bundle.read(member))
    with h5py.File(payload, "r") as handle:
        yield handle


def _camera_refs(handle, source_reference: str) -> dict[str, dict]:
    result = {}
    for canonical, candidates in CAMERA_ALIASES.items():
        for key in candidates:
            if key not in handle or not isinstance(handle[key], h5py.Dataset) or not len(handle[key]):
                continue
            encoded = np.asarray(handle[key][0]).ndim < 3
            result[canonical] = {"source": source_reference, "dataset": f"/{key}",
                                 "length": len(handle[key]),
                                 "encoding": "jpeg_bytes" if encoded else "raw_rgb"}
            break
    return result


def decode_camera_frame(handle, reference: dict, index: int) -> np.ndarray:
    value = handle[reference["dataset"]][index]
    array = np.asarray(value)
    if reference.get("encoding") == "raw_rgb" and array.ndim == 3:
        return array[..., :3].astype(np.uint8)
    payload = value.tobytes() if isinstance(value, np.ndarray) else bytes(value)
    image = cv2.imdecode(np.frombuffer(payload.rstrip(b"\0"), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode {reference['dataset']}[{index}]")
    if reference.get('encoding') == 'jpeg_rgb':
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def decode_native_rgb(handle, reference: dict, frame: int) -> np.ndarray:
    encoding = reference.get("encoding")
    color_order = reference.get("decoded_color_order", "rgb" if encoding == "raw_rgb" else None)
    if encoding not in {"raw_rgb", "jpeg_bytes"} or color_order not in {"rgb", "bgr"}:
        raise DatasetContractError("camera encoding requires explicit decoded_color_order rgb/bgr")
    image = decode_camera_frame(handle, reference, frame)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise DatasetContractError("camera frame must have three color channels")
    # decode_camera_frame returns OpenCV's array unchanged. Historical files
    # may have encoded RGB directly with cv2, so a blanket BGR swap is wrong.
    return image[..., ::-1].copy() if color_order == "bgr" else image.copy()

def read_native_joints(handle, datasets: list[str], selector: int | slice, n: int) -> np.ndarray:
    if len(datasets) != 4:
        raise DatasetContractError("expected four native joint fields in L6,Lg,R6,Rg order")
    parts = []
    for name, width in zip(datasets, (6, 1, 6, 1)):
        field = handle[name]
        if len(field) != n:
            raise DatasetContractError("joint field length differs from frozen episode")
        if field.shape != (n, width) and not (width == 1 and field.shape == (n,)):
            raise DatasetContractError(f"invalid native joint field shape: {name} {field.shape}")
        values = np.asarray(field[selector], dtype=np.float32)
        if isinstance(selector, int):
            values = np.atleast_1d(values)
        elif values.ndim == 1 and width == 1:
            values = values[:, None]
        if values.shape[-1] != width or not np.isfinite(values).all():
            raise DatasetContractError(f"invalid joint values or shape: {name}")
        parts.append(values)
    return np.concatenate(parts, axis=-1)
