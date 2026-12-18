"""Persist matched model forecasts and measured online camera frames."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from awam.contracts.common import project_path, file_sha256


def write_comparison(
    path: Path,
    predicted,
    actual,
    *,
    call_index: int,
    start_step: int,
    action_horizon: int,
) -> dict:
    import imageio.v2 as imageio

    if (len(predicted) - 1) <= 0 or action_horizon % (len(predicted) - 1):
        raise ValueError("forecast frame/action grid is not integral")
    stride = action_horizon // (len(predicted) - 1)
    offsets = list(range(0, len(actual), stride))
    if offsets[-1] != len(actual) - 1:
        raise ValueError("executed prefix does not end on forecast frame grid")
    frames = []
    for offset in offsets:
        pred = np.asarray(predicted[offset // stride], dtype=np.uint8)
        gt = np.asarray(actual[offset], dtype=np.uint8)
        if pred.shape != gt.shape:
            raise ValueError("prediction and online GT camera geometry differ")
        frames.append(np.concatenate((pred, gt), axis=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=8, macro_block_size=2) as writer:
        for frame in frames:
            writer.append_data(frame)
    return {
        "path": project_path(path),
        "sha256": file_sha256(path),
        "fps": 8,
        "frame_count": len(frames),
        "width": frames[0].shape[1],
        "height": frames[0].shape[0],
        "camera": "infer_vs_online_gt",
        "call_index": call_index,
        "start_simulator_step": start_step,
        "end_simulator_step": start_step + len(actual) - 1,
        "frame_offsets": offsets,
        "action_video_freq_ratio": stride,
        "evidence_role": "prediction_vs_online_execution",
    }


def concatenate_comparisons(manifest_path: Path) -> None:
    """Join call clips for navigation, preserving resets as explicit gaps."""
    import json
    import imageio.v2 as imageio

    run = json.loads(manifest_path.read_text())
    clips = [
        p["online_gt_comparison"]
        for p in run.get("prediction_videos", [])
        if p.get("online_gt_comparison")
    ]
    if not clips:
        return
    path = manifest_path.parent / "data/video/infer_vs_gt_continuous.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    previous_end = None
    with imageio.get_writer(str(path), fps=8, macro_block_size=2) as writer:
        for clip in clips:
            if (
                previous_end is not None
                and previous_end != clip["start_simulator_step"]
            ):
                card = Image.new("RGB", (clip["width"], clip["height"]), "black")
                draw = ImageDraw.Draw(card)
                draw.text(
                    (20, 40),
                    f'Unpredicted interval: sim steps {previous_end} -> {clip["start_simulator_step"]}',
                    fill="white",
                )
                draw.text(
                    (20, 65),
                    "Recovery/reset motion omitted. See full observer video.",
                    fill="white",
                )
                for _ in range(8):
                    writer.append_data(np.asarray(card))
                    count += 1
            source = Path(clip["path"])
            if not source.is_absolute():
                source = Path(__file__).resolve().parents[2] / source
            with imageio.get_reader(str(source)) as reader:
                for frame in reader:
                    writer.append_data(frame)
                    count += 1
            previous_end = clip["end_simulator_step"]
        terminal = run.get("simulator_steps")
        if terminal is not None and previous_end != terminal:
            card = Image.new("RGB", (clips[0]["width"], clips[0]["height"]), "black")
            ImageDraw.Draw(card).text(
                (20, 40),
                f"Unpredicted final interval: {previous_end} -> {terminal}. See observer video.",
                fill="white",
            )
            for _ in range(8):
                writer.append_data(np.asarray(card))
                count += 1
    run["prediction_comparison_video"] = {
        "path": project_path(path),
        "sha256": file_sha256(path),
        "fps": 8,
        "frame_count": count,
        "width": clips[0]["width"],
        "height": clips[0]["height"],
        "camera": "infer_vs_online_gt_call_montage",
        "call_count": len(clips),
        "evidence_role": "prediction_vs_online_gt_montage",
        "continuous_world_prediction": False,
        "interpolation": False,
    }
    manifest_path.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n")
