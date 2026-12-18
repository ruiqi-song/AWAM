"""Export pinned Git trees, attach assets and install only AWAM policy files.

Existing third_party worktrees are read-only inputs, including local changes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def export_tree(repo, revision, destination, records, root=None):
    destination.mkdir(parents=True, exist_ok=True)
    root = root or destination
    prefix = destination.relative_to(root).as_posix()
    command = ['git', '-C', str(repo), 'archive', revision]
    if prefix != '.':
        command.append('--prefix=' + prefix + '/')
    archive = subprocess.Popen(command, stdout=subprocess.PIPE)
    with tarfile.open(fileobj=archive.stdout, mode='r|') as stream:
        stream.extractall(root, filter='tar')
    if archive.wait() != 0:
        raise RuntimeError(f'git archive failed: {repo}')
    records.append({'path': str(destination.relative_to(ROOT)), 'commit': git(repo, 'rev-parse', revision)})
    for line in git(repo, 'ls-tree', '-r', revision).splitlines():
        info, name = line.split('\t', 1)
        mode, kind, sha = info.split()
        if mode == '160000':
            export_tree(repo/name, sha, destination/name, records, root)


def prepare(output):
    output = output.resolve()
    allowed = ROOT/'outputs'
    if not output.is_relative_to(allowed) or output == allowed or allowed.is_symlink():
        raise ValueError('official export must live beneath project-local outputs/')
    if output.exists():
        raise FileExistsError('use a new export directory; existing evidence is never overwritten')
    source = ROOT/'third_party/RoboDojo'
    records = []
    export_tree(source, 'HEAD', output, records)
    # Large released resources are referenced, never copied or rewritten.
    (output/'Assets').symlink_to((source/'Assets').resolve(), target_is_directory=True)
    policy = output/'XPolicyLab/policy/AWAM'
    if policy.exists():
        raise FileExistsError('pinned source already owns AWAM; refuse to overwrite it')
    policy.symlink_to(ROOT/'awam/adapters/robodojo', target_is_directory=True)
    hashes = {}
    for row in records:
        directory = ROOT/row['path']
        for file in directory.rglob('*'):
            if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(output):
                continue
            hashes[str(file.relative_to(output))] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest = {'schema':'awam-robodojo-official-source/v1', 'source_commits':records,
                'files_sha256':hashes, 'policy_overlay':'awam/adapters/robodojo',
                'scope':'Pinned local Git commits, unmodified evaluator; upstream currency not asserted'}
    (output/'official_source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/robodojo_official/source')
    print(prepare(parser.parse_args().output))
