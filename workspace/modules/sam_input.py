"""Prepare the denoised branch's SAM input on the original measured grid."""
import numpy as np

from modules.pipeline_contracts import integer, number, require


def preserved_l_channels(wavelengths_nm, detectors):
    """Select measured L channels in [3600, 3900) nm in source order."""
    wavelengths, detectors = np.asarray(wavelengths_nm), np.asarray(detectors)
    require(wavelengths.ndim == 1 and wavelengths.size > 0 and detectors.shape == wavelengths.shape,
            'Expected aligned one-dimensional wavelength and detector arrays')
    require(wavelengths.dtype.kind in 'fiu' and np.isfinite(wavelengths).all()
            and np.all((wavelengths >= 200) & (wavelengths <= 5000)),
            'Expected CRISM wavelengths in nm')
    require(np.isin(detectors, ['S', 'L']).all(), 'Unknown CRISM detector')
    return (detectors == 'L') & (wavelengths >= 3600) & (wavelengths < 3900)


def mix_sam_input(original, denoised, alpha, *, processed_mask=None, keep_original_channels=None,
                  block_size=64):
    """Mix aligned spectra in the same physical units, preserving unprocessed samples.

    Channels selected by keep_original_channels pass through at any alpha.
    On the remaining channels an explicit processed mask must select finite
    pairs. Without one, only finite pairs are processed.
    """
    number(alpha, 'denoised_alpha', 0, 1)
    integer(block_size, 'block_size', 1)
    original, denoised = np.asarray(original), np.asarray(denoised)
    require(original.ndim == 2 and denoised.shape == original.shape,
            'Expected aligned [pixel, channel] arrays of equal shape')
    require(original.dtype.kind in 'fiu' and denoised.dtype.kind in 'fiu',
            'SAM inputs must contain real numeric spectra')
    if processed_mask is not None:
        processed_mask = np.asarray(processed_mask)
        require(processed_mask.dtype == bool and processed_mask.shape == original.shape,
                'processed_mask must be boolean with the same [pixel, channel] shape')
    if keep_original_channels is not None:
        keep_original_channels = np.asarray(keep_original_channels)
        require(keep_original_channels.dtype == bool and keep_original_channels.shape == (original.shape[1],),
                'keep_original_channels must be a boolean mask on the spectral axis')
    result = original.astype(np.result_type(original, denoised, np.float32), copy=True)
    for start in range(0, len(result), block_size):
        rows = slice(start, start + block_size)
        x, d = original[rows], denoised[rows]
        finite = np.isfinite(x) & np.isfinite(d)
        selected = finite if processed_mask is None else processed_mask[rows]
        if keep_original_channels is not None:
            selected = selected & ~keep_original_channels
        if processed_mask is not None:
            require(not np.any(selected & ~finite), 'Nonfinite processed SAM input')
        if alpha == 1:
            result[rows][selected] = d[selected]
        elif alpha > 0:
            # Convex form of x + alpha * (d - x) avoids overflow of d - x.
            working_dtype = np.result_type(result.dtype, np.float64)
            result[rows][selected] = ((1 - alpha) * x[selected].astype(working_dtype)
                                      + alpha * d[selected].astype(working_dtype))
    return result
