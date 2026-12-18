"""One resumable collector: frozen selection, one worker per GPU, staged publish."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import queue
import shutil
import threading

from train_wam.data.artifacts import write_json
from awam.simulation.replay.bicoord import run_episode
from awam.simulation.replay.robotwin import run_task
from train_wam.data.replay.evidence import exact
from train_wam.data.replay.sources import episode_path, source_key


def _publish_staged(staged: Path, destination: Path, fingerprint: str) -> None:
    """Publish through a destination-local temporary directory.

    Replay staging commonly lives on the workspace filesystem while the
    canonical replay root lives on NAS.  Renaming directly across those
    filesystems raises EXDEV.  Copy first, then use a same-filesystem rename so
    readers never observe a partially copied episode.
    """
    temporary = destination.with_name(
        f".{destination.name}.{fingerprint}.partial")
    if destination.exists() or temporary.exists():
        raise FileExistsError(destination if destination.exists() else temporary)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(staged, temporary, symlinks=True)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def execute(row, *, runtime, staging, gpu):
    """The only dispatch between the two native simulator adapters."""
    if row['benchmark_origin'] == 'robotwin':
        return run_task(task=row['task'], archive=Path(row['archive']),
                        episodes=(row['episode'],), runtime=runtime, output=staging,
                        gpu=gpu, compare_rgb=True,
                        source_variant=row['source_variant'])['episodes'][0]
    return run_episode(task=row['task'], episode=row['episode'], source=Path(row['source']),
                       runtime=runtime, output=staging, gpu=gpu, compare_rgb=True)


def collect(rows, *, outputs, runtimes, run_root, staging_root, gpus=(0,)):
    rows = sorted(rows, key=source_key)
    if not rows or len({source_key(r) for r in rows}) != len(rows):
        raise ValueError('selection must be nonempty and have unique source identities')
    if not gpus or len(set(gpus)) != len(gpus) or any(type(g) is not int or g < 0 for g in gpus):
        raise ValueError('GPU slots must be unique non-negative integers')
    for row in rows:
        origin, task, variant, episode = source_key(row)
        if (origin not in {'robotwin', 'bicoord'} or not task or Path(task).name != task
                or task in {'.', '..'} or variant not in {'clean', 'randomized'}
                or (origin == 'bicoord' and variant != 'clean')
                or type(episode) is not int or episode < 0):
            raise ValueError(f'invalid source identity: {source_key(row)}')
    origins = sorted({r['benchmark_origin'] for r in rows})
    outputs = {b: Path(outputs[b]).resolve() for b in origins}
    runtimes = {b: Path(runtimes[b]).resolve() for b in origins}
    run_root, staging_root = Path(run_root).resolve(), Path(staging_root).resolve()
    owned_roots = [*outputs.values(), staging_root, run_root]
    if len(set(owned_roots)) != len(owned_roots):
        raise ValueError('output, staging and run roots must be distinct')
    for a in owned_roots:
        for b in owned_roots:
            if a != b and a in b.parents:
                raise ValueError('output, staging and run roots must not contain each other')
    sources = [Path(r['archive'] if r['benchmark_origin'] == 'robotwin' else r['source']).resolve()
               for r in rows]
    for owned in owned_roots:
        for source in [*sources, *runtimes.values()]:
            if owned == source or owned in source.parents or source in owned.parents:
                raise ValueError('output/staging/run must be separate from source and runtime')
    config = {'episodes': rows, 'outputs': {b: str(p) for b, p in outputs.items()},
              'runtimes': {b: str(p) for b, p in runtimes.items()}, 'staging': str(staging_root),
              'gpus': list(gpus), 'collector_schema': 'primitivex-replay-collection-v1'}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with ExitStack() as stack:
        # Lock output roots as well as the run: different runs cannot publish concurrently.
        for root in sorted(owned_roots):
            root.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((root / '.collection.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = run_root / 'selection.json'
        if frozen.exists() and json.loads(frozen.read_text()) != config:
            raise ValueError('selection/config changed; use a new run directory')
        write_json(frozen, config)
        results, jobs, guard = {}, queue.Queue(), threading.Lock()

        def save(status='RUNNING'):
            value = {'schema': config['collector_schema'], 'status': status,
                     'selection_sha256': fingerprint, 'required': len(rows),
                     'exact': sum(r['status'] == 'EXACT_REPLAY' for r in results.values()),
                     'results': [results[k] for k in sorted(results)]}
            write_json(run_root / 'status.json', value)
            return value

        for row in rows:
            origin, task, variant, episode = source_key(row)
            destination = episode_path(outputs[origin], row)
            if exact(destination, origin, episode, variant):
                results[source_key(row)] = {**row, 'status': 'EXACT_REPLAY', 'reused': True}
            elif destination.exists():
                results[source_key(row)] = {**row, 'status': 'DESTINATION_CONFLICT'}
            elif not row.get('source_complete'):
                results[source_key(row)] = {**row, 'status': 'SOURCE_TRAJECTORY_MISSING'}
            else:
                jobs.put(row)
        save()

        def worker(gpu):
            while True:
                try:
                    row = jobs.get_nowait()
                except queue.Empty:
                    return
                origin, task, variant, episode = source_key(row)
                staging = staging_root / fingerprint / f'gpu{gpu}'
                staged = staging / task / f'episode{episode}'
                destination = episode_path(outputs[origin], row)
                result = {**row, 'status': 'REPLAY_FAILED', 'gpu': gpu}
                try:
                    if staged.exists():
                        shutil.rmtree(staged)
                    if not (runtimes[origin] / 'envs').is_dir():
                        raise FileNotFoundError(runtimes[origin])
                    execution = execute(row, runtime=runtimes[origin], staging=staging, gpu=gpu)
                    if execution.get('exit_code') != 0 or not exact(staged, origin, episode, variant):
                        result['details'] = execution
                    else:
                        # Fix the owned catalog reference before the directory becomes visible.
                        manifest = json.loads((staged / 'manifest.json').read_text())
                        manifest['physics_catalog'] = str(destination / 'physics_catalog.json')
                        write_json(staged / 'manifest.json', manifest)
                        _publish_staged(staged, destination, fingerprint)
                        result['status'] = 'EXACT_REPLAY'
                except Exception as error:
                    result['error'] = f'{type(error).__name__}: {error}'
                finally:
                    if staged.exists():
                        shutil.rmtree(staged)
                with guard:
                    results[source_key(row)] = result
                    save()

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            list(pool.map(worker, gpus))
        return save('COMPLETE' if all(r['status'] == 'EXACT_REPLAY' for r in results.values())
                    else 'FINISHED_WITH_GAPS')
