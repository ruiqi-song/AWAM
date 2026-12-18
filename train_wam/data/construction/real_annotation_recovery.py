"""Evidence-bound labels for previously unlabelled, visually reviewed source pairs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

PAIR_FILE = Path(__file__).with_name('piper_recovered_pairs.json')


def recover_unlabeled_pair(document, annotation):
    key = str(annotation)
    record = next((r for r in json.loads(PAIR_FILE.read_text())['records'] if r['annotation'] == key), None)
    if record is None:
        return document, None
    # Current source labels supersede an older recovery for an unlabelled file.
    if any(s['primitive'] not in {'inactive', 'Reset'} for lane in document['lanes'].values() for s in lane):
        return document, None
    if hashlib.sha256(Path(annotation).read_bytes()).hexdigest() != record['source_annotation_sha256']:
        raise ValueError('recovered annotation source changed')
    result = deepcopy(document)
    if record.get('kind') == 'partial_grasp':
        result['lanes'][record['arm']] = [dict(primitive='Grasp', start_frame=0, end_frame=document['total_frames']-1,
            arguments=dict(arm=record['arm'],target=record['target'],collaborate='false'))]
        return result, record
    arm, contact, release = (record[k] for k in ('arm', 'contact', 'release'))
    if not 0 < contact < release < document['total_frames'] - 1:
        raise ValueError('recovered annotation interval exceeds source frames')
    result['lanes'][arm] = [
        dict(primitive='Grasp', start_frame=0, end_frame=contact,
             arguments=dict(arm=arm, target=record['target'], collaborate='false')),
        dict(primitive='Place', start_frame=contact+1, end_frame=release,
             arguments=dict(arm=arm, target=record['target'], collaborate='false',
                            placement_relation=record['destination'], precise='true')),
        dict(primitive='inactive', start_frame=release+1, end_frame=document['total_frames']-1,
             arguments=None, instruction='')]
    return result, record
