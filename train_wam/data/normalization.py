"""Frozen benchmark normalization identities shared by construction and training."""
import hashlib
from pathlib import Path

from awam.execution.codec import DatasetContractError

ROBODOJO_NORMALIZATION = Path(__file__).resolve().parents[1] / 'configs/data/normalization_robodojo.json'
ROBODOJO_NORMALIZATION_SHA256 = 'fdf8334cdfe02be5b1e2ffd982f95c10a286f5e9a5bceccf7b23fa646f6388c0'
REAL_NORMALIZATION = Path(__file__).resolve().parents[1] / 'configs/data/normalization_real.json'
REAL_NORMALIZATION_SHA256 = '3c24a627f1c2b58aaea4e35487d431e7013f7cba436b48506a73ae491b43c2fe'


def validate_real_normalization(path: Path = REAL_NORMALIZATION) -> Path:
    """Real data always uses the user-selected release-7 bytes, never refits."""
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != REAL_NORMALIZATION_SHA256:
        raise DatasetContractError('fixed real normalization hash mismatch: expected real_primitive_7')
    return path


def is_managed_real_normalization(path: Path) -> bool:
    if path.resolve() != REAL_NORMALIZATION.resolve():
        return False
    validate_real_normalization(path)
    return True


def is_managed_robodojo_normalization(path: Path) -> bool:
    """Accept only the exact managed path and parent-bound bytes."""
    if path.resolve() != ROBODOJO_NORMALIZATION.resolve():
        return False
    if hashlib.sha256(path.read_bytes()).hexdigest() != ROBODOJO_NORMALIZATION_SHA256:
        raise DatasetContractError('managed RoboDojo normalization hash mismatch')
    return True
