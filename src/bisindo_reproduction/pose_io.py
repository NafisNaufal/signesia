"""Minimal v0.2 ``.pose`` reader/writer used by the thesis pipeline.

The structure follows the writer listings in ``docs/Skripsi.pdf`` pp. 84-87
and pp. 100-101.  Coordinates and confidence are stored as separate float32
streams; a ``XYZC`` component format therefore has three stored coordinate
dimensions and one separate confidence value per point.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import struct
from typing import BinaryIO, Iterable, Sequence

import numpy as np
import numpy.ma as ma


POSE_VERSION = 0.2
_FLOAT = struct.Struct("<f")
_UINT = struct.Struct("<I")
_USHORT = struct.Struct("<H")
_TRIPLE_USHORT = struct.Struct("<HHH")
_DOUBLE_USHORT = struct.Struct("<HH")


def _read_exact(buffer: BinaryIO, size: int) -> bytes:
    value = buffer.read(size)
    if value is None or len(value) != size:
        raise ValueError(f"Unexpected end of .pose file: wanted {size} bytes")
    return value


def _read_string(buffer: BinaryIO) -> str:
    length = _USHORT.unpack(_read_exact(buffer, _USHORT.size))[0]
    return _read_exact(buffer, length).decode("utf-8")


def _write_string(buffer: BinaryIO, value: str) -> None:
    encoded = value.encode("utf-8")
    if len(encoded) > 0xFFFF:
        raise ValueError(".pose strings are limited to 65535 bytes")
    buffer.write(_USHORT.pack(len(encoded)))
    buffer.write(encoded)


@dataclass(frozen=True)
class PoseHeaderDimensions:
    width: int
    height: int
    depth: int = 0

    def write(self, buffer: BinaryIO) -> None:
        values = tuple(int(v) for v in (self.width, self.height, self.depth))
        if any(v < 0 or v > 0xFFFF for v in values):
            raise ValueError(f".pose dimensions must be unsigned shorts: {values}")
        buffer.write(_TRIPLE_USHORT.pack(*values))

    @classmethod
    def read(cls, buffer: BinaryIO) -> "PoseHeaderDimensions":
        return cls(*_TRIPLE_USHORT.unpack(_read_exact(buffer, _TRIPLE_USHORT.size)))


@dataclass
class PoseHeaderComponent:
    name: str
    points: list[str]
    limbs: list[tuple[int, int]]
    colors: list[tuple[int, int, int]]
    point_format: str = "XYZC"

    @property
    def format(self) -> str:
        return self.point_format

    def write(self, buffer: BinaryIO) -> None:
        _write_string(buffer, self.name)
        _write_string(buffer, self.point_format)
        buffer.write(_TRIPLE_USHORT.pack(len(self.points), len(self.limbs), len(self.colors)))
        for point in self.points:
            _write_string(buffer, point)
        for p1, p2 in self.limbs:
            buffer.write(_DOUBLE_USHORT.pack(int(p1), int(p2)))
        for color in self.colors:
            buffer.write(_TRIPLE_USHORT.pack(*(int(v) for v in color)))

    @classmethod
    def read(cls, buffer: BinaryIO) -> "PoseHeaderComponent":
        name = _read_string(buffer)
        point_format = _read_string(buffer)
        n_points, n_limbs, n_colors = _TRIPLE_USHORT.unpack(
            _read_exact(buffer, _TRIPLE_USHORT.size)
        )
        points = [_read_string(buffer) for _ in range(n_points)]
        limbs = [
            _DOUBLE_USHORT.unpack(_read_exact(buffer, _DOUBLE_USHORT.size))
            for _ in range(n_limbs)
        ]
        colors = [
            _TRIPLE_USHORT.unpack(_read_exact(buffer, _TRIPLE_USHORT.size))
            for _ in range(n_colors)
        ]
        return cls(name, points, limbs, colors, point_format)


@dataclass
class PoseHeader:
    version: float
    dimensions: PoseHeaderDimensions
    components: list[PoseHeaderComponent]

    @property
    def total_points(self) -> int:
        return sum(len(component.points) for component in self.components)

    @property
    def num_dims(self) -> int:
        if not self.components:
            return 0
        # The final character C is the separate confidence stream in XYZC.
        return max(len(component.point_format) for component in self.components) - 1

    def get_point_index(self, component_name: str, point_name: str) -> int:
        offset = 0
        for component in self.components:
            if component.name == component_name:
                try:
                    return offset + component.points.index(point_name)
                except ValueError as exc:
                    raise KeyError((component_name, point_name)) from exc
            offset += len(component.points)
        raise KeyError(component_name)

    def component_slices(self) -> dict[str, slice]:
        slices: dict[str, slice] = {}
        offset = 0
        for component in self.components:
            end = offset + len(component.points)
            slices[component.name] = slice(offset, end)
            offset = end
        return slices

    def write(self, buffer: BinaryIO) -> None:
        buffer.write(_FLOAT.pack(POSE_VERSION))
        self.dimensions.write(buffer)
        if len(self.components) > 0xFFFF:
            raise ValueError("Too many .pose components")
        buffer.write(_USHORT.pack(len(self.components)))
        for component in self.components:
            component.write(buffer)

    @classmethod
    def read(cls, buffer: BinaryIO) -> "PoseHeader":
        version = _FLOAT.unpack(_read_exact(buffer, _FLOAT.size))[0]
        dimensions = PoseHeaderDimensions.read(buffer)
        n_components = _USHORT.unpack(_read_exact(buffer, _USHORT.size))[0]
        components = [PoseHeaderComponent.read(buffer) for _ in range(n_components)]
        return cls(version, dimensions, components)


class PoseBody:
    """NumPy-backed v0.2 body with confidence-derived masks."""

    def __init__(
        self,
        fps: float,
        data: np.ndarray | ma.MaskedArray,
        confidence: np.ndarray,
    ) -> None:
        data_array = np.asarray(data, dtype=np.float32)
        confidence_array = np.asarray(confidence, dtype=np.float32)
        if data_array.ndim != 4:
            raise ValueError(f"Body data must have 4 dimensions, got {data_array.shape}")
        if confidence_array.shape != data_array.shape[:3]:
            raise ValueError(
                "Confidence shape must be (frames, people, points), "
                f"got {confidence_array.shape} for data {data_array.shape}"
            )
        mask = np.broadcast_to(
            (confidence_array == 0)[..., None], data_array.shape
        ).copy()
        # Preserve the underlying zero representation while exposing missing
        # coordinates through a mask, as the thesis implementation does.
        self.data = ma.array(data_array, mask=mask, copy=False)
        self.confidence = confidence_array
        self.fps = float(fps)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def mask(self) -> np.ndarray:
        return np.asarray(self.data.mask)

    def points_perspective(self) -> ma.MaskedArray:
        """Return ``(points, people, frames, dims)`` view used by the thesis."""

        return self.data.transpose(2, 1, 0, 3)

    def write(self, buffer: BinaryIO) -> None:
        frames, people, points, dims = self.data.shape
        if frames > 0xFFFFFFFF:
            raise ValueError("Too many frames to write: maximum is 2^32 - 1")
        if people > 0xFFFF:
            raise ValueError("Too many people to write")
        buffer.write(_FLOAT.pack(self.fps))
        buffer.write(_UINT.pack(frames))
        buffer.write(_USHORT.pack(people))
        buffer.write(np.asarray(self.data.data, dtype="<f4", order="C").tobytes(order="C"))
        buffer.write(np.asarray(self.confidence, dtype="<f4", order="C").tobytes(order="C"))

    @classmethod
    def read(cls, header: PoseHeader, buffer: BinaryIO) -> "PoseBody":
        fps = _FLOAT.unpack(_read_exact(buffer, _FLOAT.size))[0]
        frames = _UINT.unpack(_read_exact(buffer, _UINT.size))[0]
        people = _USHORT.unpack(_read_exact(buffer, _USHORT.size))[0]
        points = header.total_points
        dims = header.num_dims
        data_count = frames * people * points * dims
        conf_count = frames * people * points
        data_bytes = _read_exact(buffer, data_count * 4)
        conf_bytes = _read_exact(buffer, conf_count * 4)
        data = np.frombuffer(data_bytes, dtype="<f4").reshape(frames, people, points, dims).copy()
        confidence = np.frombuffer(conf_bytes, dtype="<f4").reshape(frames, people, points).copy()
        return cls(fps=fps, data=data, confidence=confidence)


@dataclass
class Pose:
    header: PoseHeader
    body: PoseBody

    def __post_init__(self) -> None:
        if self.header.total_points != self.body.data.shape[2]:
            raise ValueError(
                "Header/body point count mismatch: "
                f"{self.header.total_points} != {self.body.data.shape[2]}"
            )
        if self.header.num_dims != self.body.data.shape[3]:
            raise ValueError(
                "Header/body dimension mismatch: "
                f"{self.header.num_dims} != {self.body.data.shape[3]}"
            )

    def write(self, buffer: BinaryIO) -> None:
        if len(self.body.data.shape) != 4:
            raise ValueError(f"Body data should have 4 dimensions, not {len(self.body.data.shape)}")
        if self.header.num_dims != self.body.data.shape[-1]:
            raise ValueError(
                f"Header has {self.header.num_dims} dimensions, but body has {self.body.data.shape[-1]}"
            )
        self.header.write(buffer)
        self.body.write(buffer)

    def to_bytes(self) -> bytes:
        buffer = io.BytesIO()
        self.write(buffer)
        return buffer.getvalue()

    @classmethod
    def read(cls, source: bytes | BinaryIO) -> "Pose":
        buffer = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
        header = PoseHeader.read(buffer)
        body = PoseBody.read(header, buffer)
        return cls(header, body)

    @classmethod
    def from_file(cls, path: str) -> "Pose":
        with open(path, "rb") as stream:
            return cls.read(stream.read())

    def write_file(self, path: str) -> None:
        with open(path, "wb") as stream:
            self.write(stream)


def make_component(
    name: str,
    points: Sequence[str],
    limbs: Iterable[tuple[int, int]],
    color: tuple[int, int, int],
    point_format: str = "XYZC",
) -> PoseHeaderComponent:
    """Small helper that keeps header construction deterministic."""

    return PoseHeaderComponent(
        name=name,
        points=list(points),
        limbs=[(int(a), int(b)) for a, b in limbs],
        colors=[tuple(color)],
        point_format=point_format,
    )
