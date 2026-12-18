"""Learn memory with explicit workflow subcommands."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from pydantic_ai.messages import ModelMessagesTypeAdapter
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.api_loop import ApiAgentLoop
from awam.contracts.common import copy_verified_file
from awam.contracts.common import project_path
from awam.planner.models.api import ApiPlannerConfig, NativeAuditedApiModel
from train_awam.memory.release import prepare_candidate_corpus
from train_awam.memory.agent_learning import _frontmatter
from train_awam.memory.observation_learning import (
    produce_primitive_observation_memory,
    collect_observation_candidates,
)
from awam.cli import dispatch


# resume
class RecordedStateView:
    """Read-only view of original EnvState artifacts for native RPent read_image."""
    def __init__(self, root):
        self.root = root
        self.records = {r['step_idx']: r for r in json.loads((root/'states.json').read_text())['steps']}

    def get(self, step=-1):
        if step == -1:
            step = max(self.records)
        return SimpleNamespace(**self.records[step])

    def artifact_path(self, name, *, step=-1):
        record = self.get(step)
        if Path(name).name != name or name not in record.artifacts:
            raise ValueError("not a recorded image artifact")
        return self.root / name / f"{record.step_idx:02d}{Path(name).suffix}"

    def load_bytes(self, name, *, step=-1):
        return self.artifact_path(name, step=step).read_bytes()


def _resume_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--base-memory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--api-config', type=Path, default=Path('train_awam/configs/planner/deepseek.example.yaml'))
    args = parser.parse_args(argv)
    source, output = args.source_run.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    run_manifest = json.loads((source/'run_manifest.json').read_text())
    conversation = json.loads((source/'loop/memory_production_conversation.json').read_text())
    checkpoint = conversation['native_checkpoints']['before']
    checkpoint_path = Path(checkpoint['path']).resolve()
    if not checkpoint_path.is_relative_to(source/'loop'):
        raise ValueError('checkpoint must belong to the source run')
    payload = checkpoint_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != checkpoint['sha256']:
        raise ValueError('native executing-Agent checkpoint drift')
    config = ApiPlannerConfig.from_yaml(args.api_config)
    if config.model != run_manifest['planner_model']:
        raise ValueError('recovery requires the executing Planner model identity')
    history = ModelMessagesTypeAdapter.validate_json(payload)
    if len(history) != checkpoint['message_count']:
        raise ValueError('checkpoint message count mismatch')
    output.mkdir(parents=True)
    corpus = prepare_candidate_corpus(args.base_memory, output/'corpus')
    evidence = output/'evidence'
    evidence.mkdir()
    copy_verified_file(source/'loop/evaluation.json', evidence/'evaluation.json')
    if (source/'loop/run.log').is_file():
        copy_verified_file(source/'loop/run.log', evidence/'run.log')
    shutil.copytree(source/'loop/states', evidence/'states')
    task = run_manifest['task']
    metadata, _ = _frontmatter(corpus/'task-family'/f'task-family_bicoord_prior_t{task}.md')
    cell = f'{task}_e{run_manifest["episode"]}_checkpoint_recovery'
    recovery = {
        'source_run': project_path(source), 'source_checkpoint': checkpoint,
        'status': 'RUNNING', 'robot_actions': 0, 'independent_new_trajectory': False,
        'recovery_point': 'original execution-end native checkpoint; analysis replayed',
        'planner_model': config.model,
    }
    (output/'recovery_manifest.json').write_text(json.dumps(recovery, indent=2)+'\n')
    config.install_credentials()
    model = NativeAuditedApiModel(config.model, base_url=config.base_url,
        request_retries=config.request_retries,
        request_interval_seconds=config.request_interval_seconds)
    loop = ApiAgentLoop(model=model, dashboard_events=NullDashboardEventSink())
    loop.native_message_history = history
    loop.conversation_id = checkpoint['conversation_id']
    loop.execution_state = RecordedStateView(evidence/'states')
    try:
        result = produce_primitive_observation_memory(inference_loop=loop, model=model,
            run_dir=evidence, candidate_corpus=corpus, cell_tag=cell,
            task=task, task_language=metadata['task_language'])
        recovery['status'] = result['status']
        print(json.dumps({'status': result['status'], 'output': project_path(output)}))
    except Exception as exc:
        recovery.update(status='PRODUCTION_ERROR', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (output/'recovery_manifest.json').write_text(json.dumps(recovery, indent=2)+'\n')
        loop.close()


# collect
def _collect_cli(argv=None):
    parser = argparse.ArgumentParser(description="Index RPent observation drafts without publishing")
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    collect_observation_candidates(args.manifest, args.output)


def main(argv=None):
    return dispatch(__doc__, {'resume': _resume_cli, 'collect': _collect_cli}, argv)


if __name__ == '__main__':
    raise SystemExit(main())
