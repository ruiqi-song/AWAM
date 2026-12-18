"""Local, replayable SDK-boundary requests; never records HTTP auth headers."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path

from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models import ModelRequestParameters

_PARAMETERS = TypeAdapter(ModelRequestParameters)
_SECRET_KEYS = {'authorization', 'api_key', 'password', 'cookie', 'x-api-key',
                'access_token', 'refresh_token'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _write(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2).encode()
    temporary = path.with_suffix(path.suffix + '.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
    temporary.replace(path)


class RequestRecorder:
    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.root / 'blobs').mkdir(exist_ok=True, mode=0o700)
        self.counter = max((int(p.stem.split('_')[-1]) for p in
                            self.root.glob('request_*.json')
                            if p.stem.split('_')[-1].isdigit()), default=0)

    def capture(self, messages, settings, parameters, *, incoming, metadata):
        """Record the post-projection delegate input without altering any object."""
        self.counter += 1
        images, redactions = [], []

        def encode(value, location):
            if isinstance(value, list):
                return [encode(v, f'{location}/{i}') for i, v in enumerate(value)]
            if not isinstance(value, dict):
                return value
            if value.get('kind') == 'binary' and isinstance(value.get('data'), str):
                data = base64.b64decode(value['data'], altchars=b'-_', validate=True)
                digest = hashlib.sha256(data).hexdigest()
                path = self.root / 'blobs' / digest
                if not path.exists():
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, 'wb') as stream:
                        stream.write(data)
                if value.get('media_type', '').startswith('image/'):
                    images.append(dict(location=location, sha256=digest,
                                       media_type=value['media_type'], bytes=len(data)))
                fields = encode({k: v for k, v in value.items() if k != 'data'}, location)
                return {**fields, 'data': {'blob_sha256': digest}}
            result = {}
            for key, item in value.items():
                if key.lower() in _SECRET_KEYS:
                    result[key] = '[REDACTED]'
                    redactions.append(f'{location}/{key}')
                else:
                    result[key] = encode(item, f'{location}/{key}')
            return result

        submitted = encode(ModelMessagesTypeAdapter.dump_python(messages, mode='json'), 'submitted')
        # Incoming is already processed by RPent's capabilities/compaction.
        received = encode(ModelMessagesTypeAdapter.dump_python(incoming, mode='json'), 'incoming')
        payload = dict(messages=submitted, settings=encode(dict(settings or {}), 'settings'),
                       parameters=encode(_PARAMETERS.dump_python(parameters, mode='json'), 'parameters'))
        record = dict(schema='awam-sdk-request-v1', scope='delegate input, not HTTP wire or gateway receipt',
                      **payload, incoming_messages=received, metadata=metadata,
                      input_sha256=_digest(payload), images=images,
                      redactions=redactions, replayable=not redactions)
        self.submitted_image_count = sum(i['location'].startswith('submitted/') for i in images)
        path = self.root / f'request_{self.counter:06d}.json'
        _write(path, record)
        return path

    @staticmethod
    def response(path, response=None, *, error_type=None):
        value = {'error_type': error_type} if response is None else {
            'messages': ModelMessagesTypeAdapter.dump_python([response], mode='json')}
        _write(Path(path).with_name(Path(path).stem + '_response.json'), value)


def load_request(path):
    """Validate content and binary hashes before restoring exact native inputs."""
    path = Path(path)
    value = json.loads(path.read_text())
    payload = {k: value[k] for k in ('messages', 'settings', 'parameters')}
    if value['schema'] != 'awam-sdk-request-v1' or _digest(payload) != value['input_sha256']:
        raise ValueError('request snapshot identity mismatch')
    if not value['replayable']:
        raise ValueError('redacted request is not an exact replay input')

    def decode(item):
        if isinstance(item, list):
            return [decode(v) for v in item]
        if not isinstance(item, dict):
            return item
        if item.get('kind') == 'binary' and isinstance(item.get('data'), dict):
            digest = item['data']['blob_sha256']
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('invalid binary identity')
            data = (path.parent / 'blobs' / digest).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError('request binary identity mismatch')
            return {**item, 'data': base64.urlsafe_b64encode(data).decode()}
        return {k: decode(v) for k, v in item.items()}

    return (ModelMessagesTypeAdapter.validate_python(decode(value['messages'])),
            value['settings'], _PARAMETERS.validate_python(value['parameters']))
