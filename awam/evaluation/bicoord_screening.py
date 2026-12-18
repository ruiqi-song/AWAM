"""Fail early when assets cannot support the pinned official expert script."""
import json
from pathlib import Path


class ExpertAssetError(RuntimeError):
    pass


def validate_test_case(case: dict, task: str, seed: int, *, allow_skip=False) -> None:
    skipped = case.get('expert_check_skipped') is True
    passed = case.get('expert_check_passed') is True
    if (case.get('task') != task or case.get('reset_seed') != seed
            or seed < 100000 or not case.get('instruction')
            or (skipped and (not allow_skip or passed))
            or (not skipped and not passed)):
        raise ValueError('invalid BiCoord test-case evidence or unapproved screening bypass')


def validate_expert_assets(task: str, assets: Path) -> None:
    requirements = {
        'place_plate_and_cup': [('003_plate', 0, 2)],
        # The official sweep expert grips the brush with a scripted pose;
        # only the shovel calls grasp_actor/get_contact_point.
        'sweep_block': [('082_smallshovel', 3, 0)],
    }
    for model, variant, index in requirements.get(task, []):
        path = assets/'objects'/model/f'model_data{variant}.json'
        if not path.is_file():
            raise ExpertAssetError(f'official expert asset is missing: {path}')
        contacts = json.loads(path.read_text()).get('contact_points_pose')
        if not isinstance(contacts, list) or len(contacts) <= index:
            raise ExpertAssetError(
                f'{task}: {model}/model_data{variant}.json requires '
                f'contact_points_pose[{index}], available '
                f'{len(contacts) if isinstance(contacts, list) else 0}; '
                'changing scene seed cannot fix this asset metadata')


def require_retryable_screen(result: dict) -> None:
    """Scene planning failures may advance seeds; schema failures must stop."""
    if result.get('error_type') in {'ExpertAssetError', 'KeyError', 'IndexError',
                                  'ModuleNotFoundError', 'ImportError', 'FileNotFoundError'}:
        raise RuntimeError(
            f'non-retryable official expert error: {result["error_type"]}: '
            f'{result.get("error", "")}')


def screen_candidate(task: str, seed: int, assets: Path, *, skip: bool = False) -> dict:
    """Run the vendored official expert in an isolated GPU process."""
    import sys
    import numpy as np
    from awam.simulation.environments.bicoord import (
        build_bicoord_environment, OFFICIAL_SOURCE)
    wrapper = None
    result = {'task': task, 'reset_seed': seed, 'expert_check_passed': False,
              'expert_check_skipped': skip, 'is_test': True,
              'instruction_type': 'unseen'}
    try:
        if not skip:
            validate_expert_assets(task, assets)
        wrapper = build_bicoord_environment(
            task, seed, runtime_root=OFFICIAL_SOURCE,
            assets_root=assets, render_device='cuda:0')
        env = wrapper.env
        if skip:
            info = env.info
        else:
            info = env.play_once()
            result['expert_check_passed'] = bool(env.plan_success and env.check_success())
        if skip or result['expert_check_passed']:
            if not skip:
                wrapper.close()
                wrapper = None
                wrapper = build_bicoord_environment(
                    task, seed, runtime_root=OFFICIAL_SOURCE,
                    assets_root=assets, render_device='cuda:0')
            sys.path.insert(0, str(OFFICIAL_SOURCE / 'description/utils'))
            from generate_episode_instructions import generate_episode_descriptions
            descriptions = generate_episode_descriptions(task, [info['info']], 100)
            result['instruction'] = str(np.random.choice(descriptions[0]['unseen']))
        return result
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
        return result
    finally:
        if wrapper is not None:
            wrapper.close()


def prepare_official_job(job: dict, queue, worker_index: int) -> None:
    """Advance each task's official candidate seeds only after its prior episode."""
    import json
    import subprocess
    import sys
    from awam.evaluation.suite import ROOT, write_json
    target = Path(job['output'])
    state = json.loads(queue.read_text())
    previous = [row for row in state.get('completed', {}).values()
                if row['task'] == job['task'] and row['episode'] < job['episode']]
    if previous:
        prior = max(previous, key=lambda row: row['episode'])
        if 'next_candidate_seed' not in prior:
            raise RuntimeError('prior episode has no official seed progression; task requires investigation')
        seed = int(prior['next_candidate_seed'])
    else:
        seed = 100000
    skip = job['task'] in job.get('skip_expert_tasks', [])
    argv = job['argv_by_worker'][str(worker_index)]
    assets = argv[argv.index('--assets-root') + 1]
    while True:
        case_path = target / 'screening' / f'seed_{seed}.json'
        case_path.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-m', 'awam.evaluation.bicoord_screening',
                   '--task', job['task'], '--seed', str(seed),
                   '--assets', assets, '--output', str(case_path)]
        if skip:
            command.append('--skip-expert-check')
        with case_path.with_suffix('.log').open('w') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        case = json.loads(case_path.read_text())
        require_retryable_screen(case)
        if case.get('expert_check_passed') or (skip and not case.get('error')):
            validate_test_case(case, job['task'], seed, allow_skip=skip)
            break
        seed += 1
    job['reset_seed'] = seed
    job['next_candidate_seed'] = seed + 1
    job['official_test_case'] = str(case_path)
    argv[argv.index('--reset-seed') + 1] = str(seed)
    argv += ['--official-test-case', str(case_path)]
    if skip:
        argv.append('--skip-expert-check')
    write_json(target / 'official_case.json', case)


if __name__ == '__main__':
    import argparse
    from awam.evaluation.suite import write_json
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-expert-check', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    write_json(output, screen_candidate(args.task, args.seed, args.assets.resolve(),
                                       skip=args.skip_expert_check))
