"""Hash-bound deployment identity and inference resource admission."""
from __future__ import annotations

import json
import fcntl
import time
from pathlib import Path

from awam.contracts.common import file_sha256, require


def read_deployment_config(path: Path, checkpoint: Path, stats: Path,
                           dataset: Path | None = None) -> dict:
    payload = json.loads(path.read_text())
    require(payload.get('schema') == 'awam-primitive-deployment/v1',
            'unsupported PrimitiveWAM deployment config')
    require(payload.get('benchmark') in {'robodojo', 'bicoord'} and
            payload.get('language_condition') == 'primitive',
            'deployment requires benchmark-scoped Primitive conditioning')
    require(payload.get('sim_task') == 'robotwin_wam_3cam_384_1e-4',
            'unsupported portable deployment architecture')
    require(payload.get('inference_mode') in {'one_pass_future_cache'},
            'unsupported portable deployment inference mode')
    require(payload.get('camera_codec') in {'primitive-single-resize/v1', 'robodojo-native-antialias/v1'},
            'unsupported portable deployment camera codec')
    require(payload.get('action_shape') == [32, 14], 'deployment requires 32x14 actions')
    for key, artifact in (('checkpoint_sha256', checkpoint),
                          ('normalization_sha256', stats)):
        require(payload.get(key) == file_sha256(artifact), f'deployment {key} mismatch')
    if dataset is not None:
        require(payload.get('dataset_manifest_sha256') ==
                file_sha256(dataset / 'dataset_manifest.json'),
                'deployment dataset manifest mismatch')
        require(file_sha256(stats) == file_sha256(dataset / 'normalization.json'),
                'deployment normalization differs from selected dataset')
    return payload


def wait_for_capacity(lease, free_memory, *, required_mib=34000, timeout_s=300,
                      on_progress=lambda available, locked: None,
                      clock=time.monotonic, sleep=time.sleep):
    if (timeout_s is not None and timeout_s <= 0) or required_mib <= 0:
        raise ValueError('Positive memory requirement and resource timeout required')
    deadline=clock()+timeout_s if timeout_s is not None else float('inf')
    locked=False
    try:
        while True:
            if not locked:
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    locked=True
                except BlockingIOError:
                    pass
            available=int(free_memory())
            on_progress(available,locked)
            if locked and available>=required_mib:
                return
            if clock()>=deadline:
                raise TimeoutError(f'INFERENCE_RESOURCE_UNAVAILABLE: free={available}MiB, '
                                   f'required={required_mib}MiB, lease={locked}, wait={timeout_s}s')
            sleep(min(5,max(0,deadline-clock())))
    except BaseException:
        if locked:
            fcntl.flock(lease, fcntl.LOCK_UN)
        raise
