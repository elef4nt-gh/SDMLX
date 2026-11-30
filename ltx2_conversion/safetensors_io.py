from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
}

_NUMPY_DTYPES = {
    "BOOL": np.bool_,
    "I8": np.int8,
    "U8": np.uint8,
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
}


@dataclass(frozen=True)
class SafeTensorRecord:
    path: Path
    key: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int
    component_hint: str | None = None

    @property
    def elements(self) -> int:
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result


@dataclass(frozen=True)
class SafeTensorHeader:
    path: Path
    header_length: int
    metadata: dict[str, str]
    records: tuple[SafeTensorRecord, ...]


def dtype_itemsize(dtype: str) -> int:
    try:
        return _DTYPE_BYTES[dtype.upper()]
    except KeyError as exc:
        raise ValueError(f"Unsupported Safetensors dtype: {dtype}") from exc


def read_header(path: str | Path, *, component_hint: str | None = None) -> SafeTensorHeader:
    path = Path(path)
    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"Invalid Safetensors header in {path}")
        header_length = struct.unpack("<Q", length_bytes)[0]
        if header_length <= 0 or header_length > path.stat().st_size - 8:
            raise ValueError(f"Invalid Safetensors header length in {path}: {header_length}")
        payload = json.loads(handle.read(header_length))

    data_base = 8 + header_length
    records: list[SafeTensorRecord] = []
    for key, spec in payload.items():
        if key == "__metadata__":
            continue
        if not isinstance(spec, dict) or "data_offsets" not in spec:
            continue
        dtype = str(spec["dtype"]).upper()
        shape = tuple(int(value) for value in spec["shape"])
        start, end = (int(value) for value in spec["data_offsets"])
        expected = dtype_itemsize(dtype)
        elements = 1
        for dimension in shape:
            elements *= dimension
        if end - start != elements * expected:
            raise ValueError(f"Tensor byte count mismatch for {key} in {path}")
        if data_base + end > path.stat().st_size:
            raise ValueError(f"Tensor data exceeds file size for {key} in {path}")
        records.append(
            SafeTensorRecord(
                path=path,
                key=key,
                dtype=dtype,
                shape=shape,
                data_start=data_base + start,
                data_end=data_base + end,
                component_hint=component_hint,
            )
        )

    metadata = {str(key): str(value) for key, value in dict(payload.get("__metadata__") or {}).items()}
    return SafeTensorHeader(path, header_length, metadata, tuple(records))


def _decode_bfloat16(raw: np.ndarray) -> np.ndarray:
    words = raw.astype(np.uint32) << np.uint32(16)
    return words.view(np.float32)


def decode_float8_e4m3(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, dtype=np.uint8)
    sign = np.where(values & 0x80, -1.0, 1.0).astype(np.float32)
    exponent = ((values >> 3) & 0x0F).astype(np.int16)
    mantissa = (values & 0x07).astype(np.float32)
    normal = sign * np.exp2(exponent.astype(np.float32) - 7.0) * (1.0 + mantissa / 8.0)
    subnormal = sign * mantissa * np.float32(2.0**-9)
    decoded = np.where(exponent == 0, subnormal, normal).astype(np.float32)
    decoded[(exponent == 15) & (mantissa == 7)] = np.nan
    return decoded


def decode_float8_e5m2(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, dtype=np.uint8)
    sign = np.where(values & 0x80, -1.0, 1.0).astype(np.float32)
    exponent = ((values >> 2) & 0x1F).astype(np.int16)
    mantissa = (values & 0x03).astype(np.float32)
    normal = sign * np.exp2(exponent.astype(np.float32) - 15.0) * (1.0 + mantissa / 4.0)
    subnormal = sign * mantissa * np.float32(2.0**-16)
    decoded = np.where(exponent == 0, subnormal, normal).astype(np.float32)
    decoded[(exponent == 31) & (mantissa == 0)] = sign[(exponent == 31) & (mantissa == 0)] * np.inf
    decoded[(exponent == 31) & (mantissa != 0)] = np.nan
    return decoded


def decode_e8m0(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, dtype=np.uint8)
    words = values.astype(np.uint32) << np.uint32(23)
    decoded = words.view(np.float32)
    return np.where(values == 0, 0.0, decoded).astype(np.float32)


def read_raw(record: SafeTensorRecord) -> np.ndarray:
    with record.path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), length=0, access=mmap.ACCESS_READ) as mapped:
            raw = memoryview(mapped)[record.data_start : record.data_end]
            dtype = record.dtype.upper()
            if dtype in _NUMPY_DTYPES:
                array = np.frombuffer(raw, dtype=_NUMPY_DTYPES[dtype]).copy()
            else:
                array = np.frombuffer(raw, dtype=np.uint8).copy()
            del raw
    return array.reshape(record.shape)


def read_array(record: SafeTensorRecord) -> np.ndarray:
    raw = read_raw(record)
    dtype = record.dtype.upper()
    if dtype == "BF16":
        return _decode_bfloat16(raw)
    if dtype in {"F8_E4M3", "F8_E4M3FN"}:
        return decode_float8_e4m3(raw)
    if dtype == "F8_E5M2":
        return decode_float8_e5m2(raw)
    if dtype == "F8_E8M0":
        return decode_e8m0(raw)
    return raw


def read_json_bytes(record: SafeTensorRecord) -> dict[str, Any]:
    raw = read_raw(record)
    if raw.dtype != np.uint8:
        raise ValueError(f"Expected uint8 JSON tensor for {record.key}")
    try:
        return dict(json.loads(bytes(raw.reshape(-1)).decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid JSON tensor in {record.key}") from exc


def unswizzle_block_scales(blocked: np.ndarray, *, rows: int, columns: int) -> np.ndarray:
    row_blocks = (rows + 127) // 128
    column_blocks = (columns + 3) // 4
    padded_rows = row_blocks * 128
    padded_columns = column_blocks * 4
    expected = padded_rows * padded_columns
    if blocked.size != expected:
        raise ValueError(
            f"Blocked-scale size mismatch: got {blocked.size}, expected {expected} for {rows}x{columns}"
        )
    step1 = blocked.reshape(-1, 32, 16)
    step2 = step1.reshape(-1, 32, 4, 4).transpose(0, 2, 1, 3)
    step3 = step2.reshape(row_blocks, column_blocks, 4, 32, 4)
    step4 = step3.reshape(row_blocks, column_blocks, 128, 4)
    step5 = step4.transpose(0, 2, 1, 3)
    return step5.reshape(padded_rows, padded_columns)[:rows, :columns]
