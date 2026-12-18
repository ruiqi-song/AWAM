"""Small shared artifact operations, independent of dataset semantics."""
from typing import Iterable

import json
import os
from pathlib import Path
import tempfile
from awam.contracts.common import file_sha256 as sha256

__all__ = ["sha256", "write_json", "relative", "write_jsonl"]


def write_json(path, value):
    """Atomically replace one JSON artifact; never leave a partial destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


ROOT = Path(__file__).resolve().parents[2]

def relative(path: Path, project_root: Path = ROOT) -> str:
    # Preserve the project-local symlink path rather than storing mount paths.
    return path.absolute().relative_to(project_root.absolute()).as_posix()

def write_jsonl(path: Path, values: Iterable[dict]) -> int:
    count = 0
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
    pending.replace(path)
    return count
