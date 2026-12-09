"""Common interface of every interface contract.

A contract is the exact format of an artifact exchanged between two blocks. Every contract:

- is a dataclass whose fields are the artifact content;
- ``validate()`` raises :class:`ContractError` with a clear message if the content is malformed;
- ``save(path)`` validates and writes the artifact (producers use only this);
- ``load(path)`` reads and validates the artifact (consumers use only this);
- declares ``filename``: its default file name inside a sample/output folder.

Never read or write these files by hand: always go through ``save``/``load`` so a format error
fails at the boundary between blocks, not three modules later.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import numpy as np

T = TypeVar("T", bound="Contract")


class ContractError(ValueError):
    """An artifact does not satisfy its interface contract."""


class Contract(ABC):
    """Base class of all interface contracts."""

    #: Default file name of the artifact inside a sample or output folder.
    filename: ClassVar[str]

    @abstractmethod
    def validate(self) -> None:
        """Raise :class:`ContractError` if the content does not satisfy the contract."""

    @abstractmethod
    def _write(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def _read(cls: type[T], path: Path) -> T: ...

    def save(self, path: str | Path) -> Path:
        """Validate and write the artifact. ``path`` may be a file or a folder (uses ``filename``)."""
        path = _resolve(path, self.filename)
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write(path)
        return path

    @classmethod
    def load(cls: type[T], path: str | Path) -> T:
        """Read and validate the artifact. ``path`` may be a file or a folder (uses ``filename``)."""
        path = _resolve(path, cls.filename)
        if not path.exists():
            raise FileNotFoundError(f"{cls.__name__}: {path} does not exist")
        obj = cls._read(path)
        obj.validate()
        return obj


def _resolve(path: str | Path, filename: str) -> Path:
    path = Path(path)
    return path / filename if path.is_dir() or path.suffix == "" else path


# ----------------------------------------------------------------------------- validation helpers


def check(condition: bool, contract: str, message: str) -> None:
    """Raise :class:`ContractError` (prefixed with the contract name) unless ``condition``."""
    if not condition:
        raise ContractError(f"{contract}: {message}")


def check_array(
    contract: str,
    name: str,
    array: Any,
    *,
    ndim: int | None = None,
    shape: tuple[int | None, ...] | None = None,
    kind: str | None = None,
) -> None:
    """Check type, number of dimensions, shape (``None`` = any size) and dtype kind of an array.

    ``kind`` is a set of numpy dtype kind codes, e.g. ``"f"`` (float), ``"iu"`` (integer), ``"b"``.
    """
    check(isinstance(array, np.ndarray), contract, f"`{name}` must be a numpy array")
    if ndim is not None:
        check(array.ndim == ndim, contract, f"`{name}` must have {ndim} dims, got {array.shape}")
    if shape is not None:
        ok = len(shape) == array.ndim and all(
            s is None or s == a for s, a in zip(shape, array.shape)
        )
        check(ok, contract, f"`{name}` must have shape {shape}, got {array.shape}")
    if kind is not None:
        check(array.dtype.kind in kind, contract, f"`{name}` has dtype {array.dtype}")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
