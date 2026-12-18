"""Real Piper data uses the common PrimitiveWAM reader and native metrics."""
import numpy as np
import torch

from train_wam.data.dataset import PrimitiveWAMDataset
from awam.adapters.real import canonical_task, task_definition
from train_wam.data.native_observation import open_native_hdf5


class RealPrimitiveWAMDataset(PrimitiveWAMDataset):
    def __init__(self, *args, supervise_endpoint_padding=False, **kwargs):
        from train_wam.data.normalization import REAL_NORMALIZATION, validate_real_normalization
        kwargs.setdefault('normalization', REAL_NORMALIZATION)
        validate_real_normalization(kwargs['normalization'])
        kwargs['normalization'] = REAL_NORMALIZATION
        if kwargs.get('pretrained_norm_stats') is not None:
            validate_real_normalization(kwargs['pretrained_norm_stats'])
            kwargs['pretrained_norm_stats'] = REAL_NORMALIZATION
        super().__init__(*args, **kwargs)
        self.supervise_endpoint_padding = bool(supervise_endpoint_padding)
        self.sample_tasks = {sid: canonical_task(task) for sid, task in self.sample_tasks.items()}
        if self.manifest.get('schema') != 'piper-real-primitive-release/v1':
            raise ValueError('real reader requires a Piper release')

    def row(self, index):
        row = dict(super().row(index))
        row['source_task'] = row.get('source_task', row['task'])
        row['task'] = canonical_task(row['task'])
        row['task_instruction'] = task_definition(row['task'])['instruction']
        return row

    def raw_action_target(self, index):
        row = self.row(index)
        ref = row['target']['action_ref']
        start, valid = ref['start'], ref['valid_length']
        with open_native_hdf5(ref['source']) as handle:
            values = torch.from_numpy(np.asarray(handle[ref['dataset']][start:start+valid], np.float32))
        return torch.cat((values, values[-1:].expand(32-valid, -1)))
