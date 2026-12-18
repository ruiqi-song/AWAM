"""Native source discovery and variant-preserving episode identity."""
from pathlib import Path
import re
from zipfile import ZipFile

ARCHIVE_VARIANTS = {
    'aloha-agilex_clean_50.zip': 'clean',
    'aloha-agilex_randomized_500.zip': 'randomized',
}


def source_key(row):
    return (row['benchmark_origin'], row['task'], row.get('source_variant', 'clean'), row['episode'])


def episode_path(root, row):
    task = Path(root) / row['task']
    if row['benchmark_origin'] == 'robotwin':
        task /= row.get('source_variant', 'clean')
    return task / f"episode{row['episode']}"


def inventory(robotwin=None, bicoord=None):
    """Enumerate observed native IDs, retaining missing data/trajectory pairs."""
    robotwin = Path(robotwin) if robotwin is not None else None
    bicoord = Path(bicoord) if bicoord is not None else None
    if robotwin is None and bicoord is None:
        raise ValueError('at least one native source must be selected')
    for root in (robotwin, bicoord):
        if root is not None and not root.is_dir():
            raise FileNotFoundError(root)
    rows = []
    for archive in sorted(robotwin.glob('*/aloha-agilex_*.zip')) if robotwin else ():
        variant = ARCHIVE_VARIANTS.get(archive.name)
        if variant is None:
            continue
        with ZipFile(archive) as bundle:
            names = bundle.namelist()
        data = {int(match[1]) for name in names
                if (match := re.search(r'/data/episode(\d+)\.hdf5$', name))}
        trajectories = {int(match[1]) for name in names
                        if (match := re.search(r'/_traj_data/episode(\d+)\.pkl$', name))}
        for episode in sorted(data | trajectories):
            rows.append({'benchmark_origin': 'robotwin', 'task': archive.parent.name,
                         'episode': episode, 'source_variant': variant,
                         'archive': str(archive.resolve()),
                         'source_complete': episode in data and episode in trajectories})
    for task in sorted(bicoord.iterdir()) if bicoord else ():
        data = {int(p.stem[7:]) for p in (task / 'demo_clean/data').glob('episode*.hdf5')
                if p.stem[7:].isdigit()}
        trajectories = {int(p.stem[7:]) for p in (task / 'demo_clean/_traj_data').glob('episode*.pkl')
                        if p.stem[7:].isdigit()}
        for episode in sorted(data | trajectories):
            rows.append({'benchmark_origin': 'bicoord', 'task': task.name,
                         'episode': episode, 'source_variant': 'clean',
                         'source': str(bicoord.resolve()),
                         'source_complete': episode in data and episode in trajectories})
    return sorted(rows, key=source_key)
