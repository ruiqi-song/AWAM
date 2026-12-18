"""WAM forecasts on fixed RPent replay inputs; demonstrations never follow predictions."""
import json
from pathlib import Path
import time
import subprocess
import sys

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from awam.contracts.common import file_sha256, project_path
from awam.evaluation.offline_episode import load_episodes
from awam.execution.observation import build_three_camera_mosaic, validate_native_observation
from awam.adapters.real import load_real_conditions
from awam.planner.primitives import PrimitiveConditionRegistry, action_lane_models


def write_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_observation(handle, frame):
    observation = {'joint_action': {'vector': np.asarray(handle['joint_action/vector'][frame], np.float32)},
                   'observation': {}}
    for source, name in (('head_camera', 'head_camera'), ('left_wrist_camera', 'left_camera'), ('right_wrist_camera', 'right_camera')):
        encoded = np.asarray(handle[f'cameras/{source}'][frame], dtype=np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('invalid released camera frame')
        observation['observation'][name] = {'rgb': cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)}
    validate_native_observation(observation)
    return observation


def observation_mosaic(observation):
    return build_three_camera_mosaic(*(observation['observation'][name]['rgb']
                                       for name in ('head_camera', 'left_camera', 'right_camera')))


def action_metrics(predicted, target, mask):
    error = np.asarray(predicted)[mask] - np.asarray(target)[mask]
    if not len(error):
        return {'valid_rows': 0}
    return {'valid_rows': len(error), 'native_mae': float(np.abs(error).mean()),
            'arm_joint_mae_rad': float(np.abs(error[:, [0,1,2,3,4,5,7,8,9,10,11,12]]).mean()),
            'native_gripper_mae': float(np.abs(error[:, [6,13]]).mean()),
            'per_channel_mae': np.abs(error).mean(axis=0).tolist()}


def save_action_plot(path, predicted, target, mask, control=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 7, figsize=(18, 6), constrained_layout=True)
    for channel, axis in enumerate(axes.flat):
        axis.plot(np.arange(1, 33)[mask], target[mask, channel], label='Recorded GT', color='#333333')
        axis.plot(range(1, 33), predicted[:, channel], label='WAM (RPent instruction)', color='#d36c36')
        if control is not None:
            axis.plot(range(1, 33), control[:, channel], label='WAM (GT instruction)', color='#287dae', linestyle='--')
        axis.axvline(28, color='#888888', linewidth=.7, linestyle=':')
        axis.set_title(f'{"L" if channel < 7 else "R"} {"gripper (native)" if channel % 7 == 6 else "joint " + str(channel % 7 + 1) + " (rad)"}')
        axis.set_xlabel('Next-state offset')
        axis.grid(alpha=.2)
    handles, labels = axes[0,0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1.04), ncol=3)
    figure.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(figure)


def write_recorded_clip(path, predicted, actual, *, frame, condition_matches):
    if (predicted is not None and len(predicted) != 9) or len(actual) != 8:
        raise ValueError('real comparison requires predicted 0:4:32 and recorded 0:4:28')
    frames = []
    with imageio.get_writer(str(path), fps=7.5, macro_block_size=2) as writer:
        for pred, gt in zip(predicted[:8] if predicted is not None else actual, actual):
            pred, gt = np.asarray(pred, np.uint8), np.asarray(gt, np.uint8)
            if pred.shape != gt.shape or gt.shape != (384, 320, 3):
                raise ValueError('real prediction/recording mosaic mismatch')
            pair = np.concatenate((pred, gt), axis=1) if predicted is not None else gt
            writer.append_data(pair)
            frames.append(pair)
    return dict(path=project_path(path), sha256=file_sha256(path), fps=7.5,
                width=640 if predicted is not None else 320, height=384, frame_count=8, recorded_frame_offsets=list(range(0,29,4)),
                start_recorded_frame=frame, end_recorded_frame=frame+28,
                condition_matches_gt=condition_matches,
                camera='pred_vs_recorded_expert_mosaic' if predicted is not None else 'recorded_expert_reference',
                evidence_role='prediction_vs_recorded_expert' if predicted is not None else 'recorded_expert_reference',
                physical_execution=False, continuous_world_prediction=False)


def run(*, offline_run, checkpoint, stats, model_base, output, device='cuda:0', seed=42, inference_steps=10, limit=None, tasks=None):
    from awam.adapters.real_policy import load_real_policy
    from awam.execution.executor import PrimitiveWAMDeployment
    offline_run, output = offline_run.resolve(), output.resolve()
    outputs = Path(__file__).resolve().parents[2] / 'outputs'
    if not output.is_relative_to(outputs) or output == outputs or outputs.is_symlink():
        raise ValueError('inference output must be under real project outputs/')
    if output.exists():
        raise FileExistsError(output)
    source_identity = json.loads((offline_run / 'run_manifest.json').read_text())
    if source_identity.get('benchmark') != 'real_robot':
        raise ValueError('real inference requires a real-robot RPent replay')
    frozen = Path(source_identity['frozen'])
    frozen_manifest, episodes = load_episodes(frozen)
    if tasks:
        if set(tasks) - {e['task'] for e in episodes}:
            raise ValueError('inference task absent from frozen inputs')
        episodes = [e for e in episodes if e['task'] in set(tasks)]
    if file_sha256(frozen/'manifest.json') != source_identity['cases_manifest_sha256']:
        raise ValueError('source replay input identity drift')
    memory = Path(source_identity['memory'])
    # The original run's mounted Memory is immutable even after formal Global edits.
    output.mkdir(parents=True)
    manifest = dict(schema='awam-real-recorded-wam-inference/v1', status='LOADING',
                    offline_run=project_path(offline_run), offline_run_manifest_sha256=file_sha256(offline_run/'run_manifest.json'),
                    cases_manifest_sha256=file_sha256(frozen/'manifest.json'),
                    dataset_manifest_sha256=frozen_manifest['dataset_manifest_sha256'],
                    checkpoint=project_path(checkpoint), checkpoint_sha256=file_sha256(checkpoint),
                    stats=project_path(stats), stats_sha256=file_sha256(stats),
                    device=device, seed=seed, inference_steps=inference_steps, records=[],
                    tasks=tasks,
                    physical_execution=False, gt='recorded expert next states and RGB; not a rollout of predicted actions',
                    gt_condition_control='same input and seed, additional inference only when RPent differs from GT',
                    source_sha256={name:file_sha256(Path(name)) for name in ('awam/evaluation/real_inference.py','awam/adapters/real_policy.py','awam/execution/executor.py')})
    path = output/'manifest.json'
    write_json(path, manifest)
    try:
        config = PrimitiveWAMDeployment(checkpoint=checkpoint, dataset_stats=stats,
                                        model_base=model_base, device=device, seed=seed, inference_steps=inference_steps)
        policy = load_real_policy(config, memory_root=memory, recorded_images=True)
        policy.capture_prediction_video = False
        manifest.update(status='RUNNING', deployment=policy.deployment_identity,
                        forecast_role='action_forecast_with_recorded_expert_reference')
        write_json(path, manifest)
        for episode in episodes:
            directory = offline_run/'episodes'/episode['episode_id']
            if not (directory/'prefix_result.json').exists():
                continue
            result = json.loads((directory/'prefix_result.json').read_text())
            registry = PrimitiveConditionRegistry(load_real_conditions(memory, episode['task']))
            source = Path(episode['source'])
            if file_sha256(source) != episode['source_sha256']:
                raise ValueError('real source HDF5 drift')
            with h5py.File(source, 'r') as handle:
                for row in result['records']:
                    if limit and len(manifest['records']) >= limit:
                        break
                    if row['decision']['tool'] != 'execute_primitive':
                        continue
                    planned = registry.resolve(**action_lane_models(row['decision']['arguments']))
                    reference = row['reference']
                    expected = registry.resolve(**action_lane_models(reference['action']))
                    frame = row['frame']
                    folder = output/episode['episode_id']/f'frame_{frame:06d}'
                    folder.mkdir(parents=True)
                    observation = read_observation(handle, frame)
                    # Verify lossless frozen Planner views and native reader inputs agree.
                    for view, camera in (('head','head_camera'),('left_wrist','left_camera'),('right_wrist','right_camera')):
                        frozen_rgb = np.asarray(Image.open(frozen/episode['observations'][frame]['images'][view]))
                        if not np.array_equal(frozen_rgb, observation['observation'][camera]['rgb']):
                            raise ValueError('Planner/WAM recorded RGB parity failed')
                    started = time.monotonic()
                    predicted = np.asarray(policy._infer_action_chunk(observation, planned.instruction), np.float32)
                    video = None
                    if predicted.shape != (32,14) or not np.isfinite(predicted).all():
                        raise ValueError('invalid WAM action forecast')
                    actual = [observation_mosaic(read_observation(handle, frame+offset)) for offset in range(0,29,4)]
                    same = planned.instruction == expected.instruction
                    control = None
                    if not same:
                        control = np.asarray(policy._infer_action_chunk(observation, expected.instruction), np.float32)
                        if control.shape != (32,14) or not np.isfinite(control).all():
                            raise ValueError('invalid GT-conditioned action forecast')
                    indices = np.arange(frame+1, frame+33)
                    available = indices < len(handle['joint_action/vector'])
                    # Read terminal padding as a slice: h5py rejects repeated fancy indices.
                    end = min(frame+33, len(handle['joint_action/vector']))
                    raw = np.asarray(handle['joint_action/vector'][frame+1:end], np.float32)
                    target = np.concatenate((raw, np.repeat(raw[-1:], 32-len(raw), axis=0)))
                    train_mask = available & (indices <= reference['interval'][1]+1)
                    payload = dict(predicted=predicted, recorded_gt=target, available=available,
                                   gt_primitive_training_mask=train_mask)
                    if control is not None:
                        payload['gt_conditioned'] = control
                    np.savez_compressed(folder/'actions.npz', **payload)
                    save_action_plot(folder/'actions.png', predicted, target, available, control)
                    clip = write_recorded_clip(folder/'recorded_reference.mp4', video, actual, frame=frame, condition_matches=same)
                    # The final compared frame is offset28; offset32 is not dispatched in replay.
                    Image.fromarray(actual[7]).save(folder/'recorded_reference.png')
                    record = dict(episode_id=episode['episode_id'], task=episode['task'], frame=frame,
                                  case_id=row['case_id'], condition=planned.instruction, gt_condition=expected.instruction,
                                  condition_matches_gt=same, replay_advanced=row['advanced'],
                                  inference_seconds=time.monotonic()-started,
                                  comparison=clip, action_plot=project_path(folder/'actions.png'),
                                  action_plot_sha256=file_sha256(folder/'actions.png'),
                                  final_pair=project_path(folder/'recorded_reference.png'),
                                  final_pair_sha256=file_sha256(folder/'recorded_reference.png'),
                                  actions=project_path(folder/'actions.npz'), actions_sha256=file_sha256(folder/'actions.npz'),
                                  metrics=action_metrics(predicted,target,available),
                                  training_window_metrics=action_metrics(control if control is not None else predicted,target,train_mask),
                                  metric_interpretation='distance to recorded expert path; differing instructions are not counterfactual action GT')
                    manifest['records'].append(record)
                    write_json(path, manifest)
                    print(json.dumps({k:record[k] for k in ('episode_id','frame','condition_matches_gt','inference_seconds')}),flush=True)
            clips = [r['comparison'] for r in manifest['records'] if r['episode_id']==episode['episode_id']]
            if clips:
                montage = output/episode['episode_id']/'pred_vs_gt.mp4'
                with imageio.get_writer(str(montage), fps=7.5, macro_block_size=2) as writer:
                    for clip in clips:
                        with imageio.get_reader(clip['path']) as reader:
                            for image in reader:
                                writer.append_data(image)
                manifest.setdefault('episodes', {})[episode['episode_id']] = dict(
                    path=project_path(montage), sha256=file_sha256(montage), fps=7.5, frame_count=len(clips)*8,
                    width=320,height=384,camera='Recorded expert reference',evidence_role='recorded_expert_reference',
                    continuous_world_prediction=False, call_boundaries=[dict(start_video_frame=i*8,**clip) for i,clip in enumerate(clips)])
                write_json(path, manifest)
                subprocess.run([sys.executable, '-m', 'awam.cli.review_conversation',
                                '--offline-run', str(offline_run), '--wam-inference', str(output)], check=True)
        manifest['status'] = 'COMPLETE'
        write_json(path, manifest)
        subprocess.run([sys.executable, '-m', 'awam.cli.review_conversation',
                        '--offline-run', str(offline_run), '--wam-inference', str(output)], check=True)
    except Exception as error:
        manifest.update(status='FAILED', error_type=type(error).__name__)
        write_json(path, manifest)
        raise
    return manifest
