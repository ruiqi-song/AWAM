"""Validate the immutable task-to-episode panel before offline evaluation."""

def locked_episodes(episodes: list[dict], panel: dict, dataset_sha256: str) -> list[dict]:
    if panel['dataset_manifest_sha256'] != dataset_sha256:
        raise ValueError('fixed episode panel dataset drift')
    tasks = {e['task'] for e in episodes}
    if not tasks <= panel['tasks'].keys():
        raise ValueError('task absent from fixed episode panel')
    wanted = {panel['tasks'][t]['episode_id'] for t in tasks}
    chosen = [e for e in episodes
              if e['episode_id'] == panel['tasks'][e['task']]['episode_id']]
    if {e['episode_id'] for e in chosen} != wanted or len(chosen) != len(tasks):
        raise ValueError('cases lack a locked episode; prepare the fixed panel')
    if any(e['split'] != 'development' for e in chosen):
        raise ValueError('fixed evaluation panel requires development episodes')
    return chosen

