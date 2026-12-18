"""Read-only replay evidence checks shared by collection and annotation."""
import json
from pathlib import Path


def exact(path, origin, episode, variant=None):
    """Require authorized exact replay and a complete, parseable frame stream."""
    path = Path(path)
    try:
        manifest = json.loads((path / 'manifest.json').read_text())
        catalog = json.loads((path / 'physics_catalog.json').read_text())
        native = manifest.get('native_episode', manifest.get('episode'))
        if not (
            manifest.get('status') == 'EXACT_REPLAY'
            and (manifest.get('benchmark_origin') == origin
                 or str(manifest.get('provider', '')).startswith(origin + '_'))
            and int(manifest.get('episode', -1)) == episode
            and int(native) == episode
            and manifest.get('physics_schema') == 'primitive-replay-frame-physics-v2'
            and catalog.get('schema') == 'primitive-replay-physics-catalog-v1'
            and (path / 'evidence.jsonl').stat().st_size > 0
        ):
            return False
        if variant is not None and manifest.get('source_variant', 'clean') != variant:
            return False
        if variant == 'randomized' and manifest.get('task_config') != 'demo_randomized':
            return False
        frames = manifest.get('source_frames')
        if (manifest.get('annotation_authorized') is not True
                or type(frames) is not int or frames <= 0
                or frames != manifest.get('replay_frames')):
            return False
        count = 0
        with (path / 'evidence.jsonl').open() as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if (not isinstance(row, dict) or type(row.get('source_frame')) is not int
                            or row['source_frame'] != count):
                        return False
                    count += 1
        return count == frames
    except (OSError, ValueError, TypeError, AttributeError):
        return False
