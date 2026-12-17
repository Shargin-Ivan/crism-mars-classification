"""Select the full spatial input to LWNet before normalization and patch extraction."""
from contextlib import contextmanager
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np

from modules.pipeline_contracts import contract_dict, require
from modules.sam_input import mix_sam_input, preserved_l_channels
from .common import close_array


@contextmanager
def lwnet_input(view, branch_id, spec, directory):
    parameters = {'spec': contract_dict(spec)}
    if branch_id != 'lwnet_denoised':
        del parameters['spec']['preserve_l_3600_3900_nm']
    if branch_id != 'lwnet_denoised' or not spec.preserve_l_3600_3900_nm:
        yield view.cube, parameters
        return

    start = perf_counter()
    axis = view.prepared.spectral_axis
    keep = preserved_l_channels(axis.wavelengths_nm, axis.detectors)
    parameters['preserved_source_channel_indices'] = np.asarray(axis.channel_indices)[keep].tolist()
    parameters['original_cube'] = contract_dict(view.prepared.cube)
    if not keep.any():
        parameters['input_preparation_seconds'] = perf_counter() - start
        yield view.cube, parameters
        return

    original, processed = view.original_cube, view.processed_mask
    require(original is not None and processed is not None and original.shape == processed.shape == view.cube.shape
            and original.dtype == view.cube.dtype and processed.dtype == bool
            and original.flags.c_contiguous and processed.flags.c_contiguous,
            'Protected LWNet input requires aligned original samples and the N2N4M processed mask')
    channels = view.cube.shape[-1]
    raw = original.reshape(-1, channels)
    denoised = view.cube.reshape(raw.shape)
    mask = processed.reshape(raw.shape)
    valid = view.valid_samples.reshape(raw.shape)
    # Every neighboring patch reads the same prepared values. Keep scratch on the results volume.
    with TemporaryFile(dir=directory) as scratch:
        cube = np.memmap(scratch, dtype=denoised.dtype, mode='w+', shape=view.cube.shape)
        try:
            flat = cube.reshape(raw.shape)
            for first in range(0, len(raw), 1024):
                rows = slice(first, first + 1024)
                flat[rows] = mix_sam_input(raw[rows], denoised[rows], 1,
                                           processed_mask=mask[rows] & valid[rows],
                                           keep_original_channels=keep, block_size=1024)
            parameters['input_preparation_seconds'] = perf_counter() - start
            yield cube, parameters
        finally:
            close_array(cube)
