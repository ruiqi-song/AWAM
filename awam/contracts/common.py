from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """An AWAM boundary rejected untrusted or inconsistent input."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_value(value: Any) -> Any:
    if is_dataclass(value):
        return _canonical_value(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {
            "__bytes_sha256__": hashlib.sha256(value).hexdigest(),
            "size": len(value),
        }
    if isinstance(value, dict):
        return {str(key): _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    # Keep numpy/torch optional at the contract layer while hashing arrays by
    # full content rather than their truncated string representation.
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            array = (
                value.detach().cpu().contiguous().numpy()
                if hasattr(value, "detach")
                else value
            )
            payload = memoryview(array).tobytes()
            return {
                "__array_sha256__": hashlib.sha256(payload).hexdigest(),
                "dtype": str(array.dtype),
                "shape": list(array.shape),
            }
        except (TypeError, ValueError, BufferError):
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_verified_file(source: str | Path, target: str | Path) -> Path:
    """Atomically copy bytes and verify them without filesystem fast-copy paths."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        if not source.is_file():
            raise FileNotFoundError(source)
        return target
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", dir=target.parent
    )
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    try:
        with os.fdopen(descriptor, "wb") as output, source.open("rb") as input_stream:
            for block in iter(lambda: input_stream.read(1024 * 1024), b""):
                output.write(block)
                digest.update(block)
        expected = digest.hexdigest()
        require(
            file_sha256(temporary) == expected and file_sha256(source) == expected,
            "file copy failed verification or source changed during copy",
        )
        temporary.chmod(source.stat().st_mode & 0o777)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def project_path(path: str | Path) -> str:
    """Return a stable project-relative artifact/dependency path.

    ``data/datasets`` and ``data/models`` may be mounted through project-owned
    symlinks, so compare both the repository tree and those logical roots.
    Manifests must never persist machine-global mount prefixes.
    """
    repository = Path(__file__).resolve().parents[2]
    value = Path(path).resolve()
    logical_roots = (
        Path("outputs"),
        Path("data/datasets"),
        Path("data/models"),
        Path("data_public/data_models"),
        Path("data_public/awam_data"),
        Path("data_public"),
        Path("third_party"),
        Path("ckpts"),
    )
    for logical in logical_roots:
        physical = (repository / logical).resolve()
        try:
            return str(logical / value.relative_to(physical))
        except ValueError:
            pass
    try:
        return str(value.relative_to(repository))
    except ValueError as exc:
        raise ContractError(f"path is outside project-owned roots: {value}") from exc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def write_json(path: Path, payload: Any) -> None:
    """Atomically persist plain JSON evidence; reject nonfinite values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def append_jsonl(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
