"""RoboDojo environment assembly for the shared RPent AWAM episode.

The simulator runs in its own Isaac interpreter and exposes the pinned RPent
RPC interface. No task instruction, Memory, reward or annotation endpoint is
passed to the low-level policy. The source Primitive condition is its only
language input.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import traceback
from typing import Any


from awam.contracts.common import canonical_hash, file_sha256, project_path
from awam.contracts.robodojo import TEMPLATE_CONTRACT, load_released_conditions
from awam.execution.executor import PrimitiveWAMDeployment, load_native_policy
from awam.adapters.robodojo.policy import RoboDojoPrimitiveSession
from awam.memory.bindings import default_memory_root
from awam.memory.layered import LayeredPlannerMemory


DEFAULT_DATASET = Path('data/datasets/robodojo_primitive_9')

OBSERVATION_TASKS = frozenset({
    'imitate_sorting_sequence', 'make_kong', 'match_and_pick_from_conveyor',
    'pick_from_conveyor_by_image', 'play_tic_tac_toe',
})
REFERENCE_SCHEDULE_TASKS = frozenset({
    'imitate_sorting_sequence', 'make_kong', 'play_tic_tac_toe',
})


def native_client_metadata(task, layout, device, step_limit):
    return dict(task=task,layout=layout,env_cfg_type='arx_x5',device_id=device,
                num_envs=1,max_episode_steps=step_limit,mode='dev',random=False)


def _validate_observation_capabilities(task: str, capabilities: dict) -> None:
    if not capabilities.get('passive_observe'):
        raise RuntimeError(f'{task} requires native passive-observe RPC')
    if not capabilities.get('observe_policy_targets'):
        raise RuntimeError(f'{task} requires explicit policy targets during Observe')
    if task in REFERENCE_SCHEDULE_TASKS and not capabilities.get('reference_schedule'):
        raise RuntimeError(f'{task} requires native reference-arm scheduling')


def preflight(dataset: Path, memory: Path | None, task: str | None = None) -> dict[str, Any]:
    """Audit released language, task identity and Memory without models/motion."""
    manifest_path = dataset / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'PASS' or manifest.get('training_authorized') is not True:
        raise ValueError('RoboDojo requires a reviewed, authorized Primitive dataset')
    if manifest.get('artifacts_sha256', {}).get('episodes.jsonl') != file_sha256(dataset / 'episodes.jsonl'):
        raise ValueError('RoboDojo episode inventory differs from its release')
    names = sorted({row['task'] for row in map(json.loads,
        (dataset / 'episodes.jsonl').read_text().splitlines())})
    if task is not None and task not in names:
        raise ValueError(f'unknown RoboDojo dataset task: {task}')
    corpus = LayeredPlannerMemory(memory, benchmark='robodojo') if memory else None
    if corpus is not None:
        corpus.verify_integrity()
        if corpus.manifest.get('source_release_manifest_sha256') != file_sha256(manifest_path):
            raise ValueError('RoboDojo Memory was built from another dataset manifest')
    from awam.planner.primitives import PrimitiveConditionRegistry, source_primitive_action, action_lane_models
    counts = {}
    for name in [task] if task else names:
        steps = load_released_conditions(dataset, name)
        registry = PrimitiveConditionRegistry(steps)
        for planned in steps:
            resolved = registry.resolve(**action_lane_models(source_primitive_action(
                planned.step.left, planned.step.right)))
            if resolved.instruction != planned.condition:
                raise ValueError(f'Planner instruction differs from release: {name}')
        if corpus is not None:
            corpus.require_task(name)
        counts[name] = len(steps)
    return {
        'schema': 'awam-robodojo-preflight/v1', 'benchmark': 'robodojo',
        'status': 'PASS', 'dataset': project_path(dataset),
        'dataset_manifest_sha256': file_sha256(manifest_path),
        'template_contract': TEMPLATE_CONTRACT, 'catalog_split': 'train',
        'task_conditions': counts, 'memory': project_path(memory) if memory else None,
        'memory_manifest_sha256': file_sha256(memory / 'release_manifest.json') if memory else None,
        'capability_limits': {
            'passive_wait': 'Supported by observe RPC for external-event tasks; live capability check required',
            'source_observe_tasks': sorted(OBSERVATION_TASKS),
            'physical_primitive_verification': 'UNVERIFIED',
            'random_variants': 'NOT_CERTIFIED_BY_BASE_TASK_CATALOG',
        },
        'live_evaluation': 'NOT_RUN', 'model_effectiveness': 'NOT_EVALUATED',
    }




def _checkpoint_lineage(checkpoint: Path, dataset: Path, stats: Path,
                        deployment_config: Path | None = None) -> dict[str, Any]:
    """Reject the task-SFT baseline or unrelated normalization as PrimitiveWAM."""
    if deployment_config is not None:
        from awam.execution.deployment import read_deployment_config
        read_deployment_config(deployment_config, checkpoint, stats, dataset)
        return {'deployment_config': project_path(deployment_config),
                'deployment_config_sha256': file_sha256(deployment_config),
                'lineage_evidence': 'explicit portable deployment declaration',
                'original_training_identity_verified': False,
                'physical_head_in_control': False}
    import yaml
    config = checkpoint.resolve().parents[2] / 'config.yaml'
    payload = yaml.safe_load(config.read_text())
    train = payload.get('data', {}).get('train', {})
    if train.get('_target_') not in {
            'train_wam.data.dataset.PrimitiveWAMDataset',
            'train_wam.data.physical_head.PhysicalHeadDataset'}:
        raise ValueError('checkpoint must be trained with Primitive-condition language')
    if Path(str(train.get('root', ''))).resolve() != dataset.resolve():
        raise ValueError('checkpoint training dataset differs from the selected Primitive release')
    expected = dataset / 'normalization.json'
    manifest = json.loads((dataset / 'dataset_manifest.json').read_text())
    if (file_sha256(stats) != file_sha256(expected) or
            manifest['artifacts_sha256'].get('normalization.json') != file_sha256(expected)):
        raise ValueError('checkpoint normalization differs from the released RoboDojo codec')
    identity_path = config.parent / 'job_identity.json'
    identity = json.loads(identity_path.read_text())
    recorded = identity.get('budget', {}).get('data_sha256', {})
    if recorded.get('dataset_manifest.json') != file_sha256(dataset / 'dataset_manifest.json'):
        raise ValueError('checkpoint training identity does not bind this dataset manifest')
    if recorded.get('normalization.json') != file_sha256(stats):
        raise ValueError('checkpoint training identity does not bind these normalization statistics')
    return {'training_config': project_path(config),
            'training_config_sha256': file_sha256(config),
            'training_identity': project_path(identity_path),
            'training_identity_sha256': file_sha256(identity_path),
            'physical_head_in_control': False}


def main(argv: list[str] | None = None, *, post_episode_memory=None, private_observer_factory=None, session_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=('robodojo',), default='robodojo')
    parser.add_argument('--task')
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--catalog-source', choices=('memory', 'dataset'), default='memory',
                        help='Published Memory catalog by default; no training dataset is read')
    parser.add_argument('--planner-memory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--deployment-config', type=Path,
                        help='Hash-bound portable deployment JSON instead of original train directory')
    parser.add_argument('--stats', type=Path)
    parser.add_argument('--model-base', type=Path, default=Path('data_public/data_models'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--gpu-wait-seconds', type=float, default=0,
                        help='GPU admission timeout; zero queues until the reserved GPU is available')
    parser.add_argument('--policy-seed', type=int, default=0)
    parser.add_argument('--inference-steps', type=int, default=10)
    parser.add_argument('--execution-steps', type=int, choices=(25, 28),
                        help='Executed prefix per decision; defaults to backend setting')
    parser.add_argument('--planner-config', type=Path)
    parser.add_argument('--env-url', help='Dedicated RPent RoboDojo dev-mode HTTP RPC server')
    parser.add_argument('--layout', type=int, default=0)
    parser.add_argument('--record-transitions', action='store_true',
                        help='Save synchronized real pre/post observations and actions across the persistent task episode')
    parser.add_argument('--record-physical-head', action='store_true',
                        help='Record every joint-rollout video/action/head prediction without feeding it to RPent or controlling execution')
    parser.add_argument('--sim-device', type=int, default=0)
    parser.add_argument('--max-steps', type=int, help='Must match dedicated environment server')
    args = parser.parse_args(argv)
    if not 0 <= args.gpu_wait_seconds < float('inf'):
        parser.error('--gpu-wait-seconds must be finite and nonnegative')
    if args.deployment_config is not None and args.checkpoint is None:
        parser.error('--deployment-config requires --checkpoint')
    if not args.preflight_only:
        if args.catalog_source == 'memory' and args.deployment_config is None:
            parser.error('Memory-catalog deployment requires --deployment-config and --stats')
        if args.catalog_source == 'memory' and args.stats is None:
            parser.error('Memory-catalog deployment requires explicit --stats')
        required = ('task', 'checkpoint', 'planner_config', 'env_url', 'max_steps')
        missing = [name for name in required if getattr(args, name) is None]
        if missing:
            parser.error('live evaluation requires ' + ', '.join('--' + n.replace('_', '-') for n in missing))
        execution_steps = args.execution_steps or 28
        if args.max_steps < execution_steps:
            parser.error(f'--max-steps must permit at least {execution_steps} steps')
    output = args.output.resolve()
    output_root = Path(__file__).resolve().parents[2] / 'outputs'
    if output_root.is_symlink() or output == output_root or not output.is_relative_to(output_root):
        parser.error('--output must be a new run beneath the real project-local outputs/')
    protected = (args.dataset.resolve(), (args.planner_memory or default_memory_root('robodojo')).resolve())
    if any(output == root or output.is_relative_to(root) for root in protected):
        parser.error('--output must not overlap a dataset or released Memory corpus')
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists():
        parser.error(f'refusing to overwrite existing run: {output}')
    memory_root = (args.planner_memory or default_memory_root('robodojo')).resolve()
    report = {'schema': 'awam-robodojo-evaluation/v1', 'benchmark': 'robodojo',
              'task': args.task, 'memory_scope': 'full', 'status': 'RUNNING', 'simulator_steps': 0,
              'episode': args.layout, 'layout': args.layout,
              'checkpoint': project_path(args.checkpoint) if args.checkpoint else None,
              'native_task_success': None, 'live_evaluation': 'NOT_RUN'}
    environment = None
    gpu_lease = None
    try:
        from awam.adapters.robodojo.catalog import preflight_memory, load_memory_conditions
        report['preflight'] = (preflight_memory(memory_root, args.task) if args.catalog_source == 'memory'
                               else preflight(args.dataset, memory_root, args.task))
        stats = args.stats or args.dataset / 'normalization.json'
        if args.deployment_config is not None:
            if args.catalog_source == 'memory':
                from awam.execution.deployment import read_deployment_config
                portable = read_deployment_config(args.deployment_config, args.checkpoint, stats)
                if portable['dataset_manifest_sha256'] != report['preflight']['source_dataset_manifest_sha256']:
                    raise ValueError('deployment and Memory source identities differ')
                report['lineage'] = {'deployment_config': project_path(args.deployment_config),
                    'original_training_identity_verified': False, 'training_dataset_read': False}
            else:
                report['lineage'] = _checkpoint_lineage(args.checkpoint, args.dataset, stats,
                                                       args.deployment_config)
        if args.preflight_only:
            report['status'] = 'PREFLIGHT_PASS'
            return 0
        if args.deployment_config is None:
            report['lineage'] = _checkpoint_lineage(args.checkpoint, args.dataset, stats)
        # Serialize same-device model construction across evaluation batches.
        # Simulation services may coexist, but two WAM loaders must not race.
        if args.device.startswith('cuda'):
            import os
            import subprocess
            logical = int(args.device.split(':')[1]) if ':' in args.device else 0
            physical = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
            gpu = physical[logical] if physical and physical[0] else str(logical)
            gpu_lease = open(f'/tmp/awam_wam_gpu_{gpu}.lock', 'a')
            report['status'] = 'WAITING_INFERENCE_GPU'
            manifest_path.write_text(json.dumps(report, indent=2, default=str) + '\n')
            from awam.execution.deployment import wait_for_capacity
            def capacity_progress(available, locked):
                report['resource_wait'] = dict(gpu=gpu, free_mib=available,
                    required_mib=34000, lease_acquired=locked)
                manifest_path.write_text(json.dumps(report, indent=2, default=str) + '\n')
            wait_for_capacity(gpu_lease, lambda: int(subprocess.check_output(
                ['nvidia-smi', '-i', gpu, '--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'], text=True, timeout=10).strip()),
                on_progress=capacity_progress,
                timeout_s=args.gpu_wait_seconds or None)
            report['status'] = 'INITIALIZING'
            manifest_path.write_text(json.dumps(report, indent=2, default=str) + '\n')
        deployment = PrimitiveWAMDeployment(checkpoint=args.checkpoint, dataset_stats=stats,
            model_base=args.model_base, device=args.device, seed=args.policy_seed,
            inference_steps=args.inference_steps, deployment_config=args.deployment_config,
            execute_prefix_steps=args.execution_steps or 28)
        identity = deployment.identity()
        if args.record_physical_head and identity['inference_mode'] != 'one_pass_future_cache':
            raise ValueError('--record-physical-head requires official one-pass deployment')
        report['deployment'] = identity
        from awam.planner.models.api import ApiPlannerConfig, NativeAuditedApiModel
        config = ApiPlannerConfig.from_yaml(args.planner_config)
        config.install_credentials()
        model = NativeAuditedApiModel.from_config(config, benchmark="robodojo")
        report['planner_model'] = config.model
        report['prior_reason_policy'] = model.prior_reason_policy
        from rpent.utils.rpc.http_rpc import HttpRpcClient
        capabilities = HttpRpcClient(args.env_url).call('env.get_capabilities', timeout_s=5)
        _validate_observation_capabilities(args.task, capabilities)
        report['live_capabilities'] = capabilities
        from rpent.utils.rpc.http_rpc import HttpRpcClient
        from robots.robodojo.env_client import RoboDojoEnvClient
        from awam.simulation.environments.robodojo import RoboDojoEnvironment
        expected_meta = native_client_metadata(args.task,args.layout,args.sim_device,args.max_steps)
        client = RoboDojoEnvClient(HttpRpcClient(args.env_url), expected_meta=expected_meta)
        environment = RoboDojoEnvironment(client, max_steps=args.max_steps)
        # Finish native scene reset before allocating policy weights on the same GPU.
        policy = load_native_policy(deployment)
        if args.record_physical_head:
            from awam.execution.physical_review import load_physical_head, PhysicalHeadDiagnosticPolicy
            head, mask = load_physical_head(args.checkpoint,
                expected_sha256=identity['checkpoint_sha256'], device=args.device)
            policy = PhysicalHeadDiagnosticPolicy(policy, head, output / 'physical_head',
                checkpoint_sha256=identity['checkpoint_sha256'], training_mask=mask)
            report['physical_head'] = {'mode': 'diagnostic_only', 'controls_execution': False,
                'planner_feedback': False, 'online_memory_updates': False,
                'training_mask': list(mask)}
        observer=private_observer_factory(environment) if private_observer_factory else None
        session = (session_factory or RoboDojoPrimitiveSession)(environment, policy, output / 'actions', execution_steps=args.execution_steps,private_observer=observer)
        session.record_transitions = args.record_transitions
        report['environment'] = expected_meta
        report['status'] = 'RUNNING'
        report['live_evaluation'] = 'RUNNING'
        report['evaluation_scope'] = 'RPent dedicated-layout integration; not official full benchmark scoring'
        manifest_path.write_text(json.dumps(report, indent=2) + '\n')
        from awam.evaluation.episode import evaluate_episode
        try:
            steps = (load_memory_conditions(memory_root, args.task) if args.catalog_source == 'memory'
                     else load_released_conditions(args.dataset, args.task))
            runtime_capabilities = None
            if args.task == 'classify_objects_by_language' and args.catalog_source == 'memory':
                from awam.adapters.robodojo.catalog import bind_language_classification_conditions
                steps, runtime_capabilities = bind_language_classification_conditions(
                    steps, environment.task_instruction)
                report['episode_binding'] = {
                    'source': 'public_task_instruction', 'conditions': len(steps),
                    'capability_status': 'ESTIMATED_NOT_VALIDATED'}
            if args.task == 'general_pickup' and args.catalog_source == 'memory':
                from awam.adapters.robodojo.catalog import bind_pickup_target_conditions
                steps, runtime_capabilities = bind_pickup_target_conditions(steps, environment.task_instruction)
                report['episode_binding'] = dict(source='public_task_instruction',
                    conditions=len(steps), capability_status='ESTIMATED_NOT_VALIDATED')
            from awam.planner.toolkit import execute_primitive_input_schema
            schema_path = output / 'tool_schema.json'
            schema_path.write_text(json.dumps(execute_primitive_input_schema(), indent=2) + '\n')
            report['tool_schema_sha256'] = file_sha256(schema_path)
            result = evaluate_episode(model=model, steps=steps, observe_scene=session.observe,
                execute_primitive=session.execute, task_success=environment.solved,
                evaluation_stopped=session.stopped, recover_arms=session.recover,
                reset_arms=session.reset, capture_state=environment.snapshot,
                task_instruction=environment.task_instruction, task=args.task, benchmark='robodojo',
                output_dir=output / 'loop', seed=args.layout, task_config='arx_x5',
                layered_memory=LayeredPlannerMemory(memory_root, benchmark='robodojo'),
                memory_enabled=True,
                checkpoint_identity=canonical_hash(identity), post_episode_memory=post_episode_memory,
                execution_steps=session.execution_steps,
                runtime_capabilities=runtime_capabilities)
            infrastructure_error = getattr(environment, 'infrastructure_error', None)
            report.update(status='ERROR' if infrastructure_error else 'PASS' if result.success else 'ERROR' if result.error else 'FAIL',
                          error=infrastructure_error or result.error, evaluation=asdict(result),
                          native_task_success=None if infrastructure_error else result.success, live_evaluation='COMPLETED')
            return 2 if infrastructure_error else 0 if result.success else 2 if result.error else 1
        finally:
            report['simulator_steps'] = environment.action_steps
            report['planner_audits'] = getattr(model, 'context_audits', [])
            report['planner_context_audits'] = report['planner_audits']
            states_path = output / 'loop' / 'states' / 'states.json'
            if states_path.is_file():
                report['tool_trace'] = [
                    {'step_idx': row.get('step_idx'), 'command': row.get('command') or {},
                     'result': row.get('result') or {}}
                    for row in json.loads(states_path.read_text()).get('steps', [])]
    except Exception as exc:
        report.update(status='ERROR', error=f'{type(exc).__name__}: {exc}',
                      traceback=traceback.format_exc())
        return 2
    finally:
        if environment is not None:
            try:
                environment.close()
            except Exception as exc:
                report['environment_close_error'] = f'{type(exc).__name__}: {exc}'
        diagnostic_trace = output / 'physical_head' / 'predictions.jsonl'
        if args.record_physical_head and diagnostic_trace.is_file():
            report['physical_head_diagnostics'] = {
                'path': project_path(diagnostic_trace),
                'sha256': file_sha256(diagnostic_trace),
                'calls': len(diagnostic_trace.read_text().splitlines()),
                'controls_execution': False,
            }
        if gpu_lease is not None:
            gpu_lease.close()
        temporary = output / 'run_manifest.tmp'
        temporary.write_text(json.dumps(report, indent=2, default=str) + '\n')
        temporary.replace(manifest_path)
        print(json.dumps({'status': report['status'], 'report': project_path(manifest_path)}))


if __name__ == '__main__':
    raise SystemExit(main())
