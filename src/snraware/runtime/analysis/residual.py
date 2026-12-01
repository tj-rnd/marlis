"""Paired complex residual QC, matching the transferred no-mask definitions."""
import numpy as np
from ..contracts import DenoisingPair, QCRecord
from ..reconstruction import centered_transform


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    denominator = np.sqrt(np.sum(a*a) * np.sum(b*b))
    return float(abs(np.clip(np.sum(a*b)/denominator, -1, 1))) if denominator > 0 else None


def _slice(output, residual):
    real = _pearson(output.real, residual.real)
    imag = _pearson(output.imag, residual.imag)
    magnitude = abs(residual)
    h, w = magnitude.shape
    edges = h*(w-1)+(h-1)*w
    z = magnitude - magnitude.mean()
    variance = np.sum(z*z)
    products = np.sum(z[:, :-1]*z[:, 1:]) + np.sum(z[:-1, :]*z[1:, :])
    moran = float(magnitude.size/edges*products/variance) if edges > 0 and variance > 0 else None
    return {'correlation': (real+imag)/2 if real is not None and imag is not None else None,
            'real_correlation': real, 'imaginary_correlation': imag, 'moran_i': moran}


def _aggregate(output, residual):
    rows = [_slice(o, r) for o, r in zip(output, residual)]
    result = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        valid = [v for v in values if v is not None]
        result[name] = {'per_slice': values, 'mean': float(np.mean(valid)) if valid else None,
                        'sd': float(np.std(valid, ddof=1)) if len(valid)>1 else None,
                        'valid_slices': len(valid), 'total_slices': len(rows)}
    return result


def residual_qc(pair: DenoisingPair, *, measured_mask=None) -> QCRecord:
    """Full and optional measured-support QC on every z slice (no ROI).

    R=input-output. Correlation averages absolute real/imag Pearson values;
    undefined components stay None. Signed Moran's I uses magnitude R and
    binary four-neighbor adjacency without wrap or row standardization.
    Project the complex residual before magnitude for acquired-support metrics.
    """
    if not isinstance(pair, DenoisingPair):
        raise TypeError('Supply a DenoisingPair')
    original = np.asarray(pair.input_image.data, dtype=np.complex128)
    output = np.asarray(pair.output_image.data, dtype=np.complex128)
    residual = original-output
    if not np.isfinite(residual).all():
        raise ValueError("Residual is outside finite complex128 range")
    values = {'full': _aggregate(output, residual), 'acquired_support': None,
              'definition': 'R=input-output; absolute component Pearson mean; signed magnitude four-neighbor Moran I; all slices, no ROI'}
    if measured_mask is not None:
        mask = np.asarray(measured_mask)
        if mask.dtype != bool or mask.shape != original.shape[:2] or not mask.any():
            raise ValueError('Measured mask must be a nonempty boolean (z,y) array')
        if mask.all():
            values['acquired_support'] = values['full']
        else:
            projected = centered_transform(residual, axes=(0,1,2)) * mask[:,:,None]
            projected = centered_transform(projected, axes=(0,1,2), inverse=True)
            values['acquired_support'] = _aggregate(output, projected)
    return QCRecord(status='available', values=values)
