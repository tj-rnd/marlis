"""Readout-profile correction and noise-derived scaling; no Gaussian filtering."""

from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from ..contracts import CartesianKSpace, ImageVolume, NoiseMeasurements, ProcessingResult
from ..reconstruction.fft import centered_transform


def _readonly(array):
    result = np.array(array, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, eq=False)
class NoiseCalibration:
    """Read-only calibration arrays in readout-image coordinates and raw units.

    sigma is the component RMS after profile division, not a background-fitted
    SD. The image component scale is sigma * sqrt(acquired fraction), under
    the stated FFT/noise assumptions. For POCS it is only the historical
    measured-support estimate; nonlinear propagation is not validated. It is
    not a general CS propagation model.
    """
    raw_readouts: np.ndarray
    readout_images: np.ndarray
    mean_magnitude: np.ndarray
    observed_power: np.ndarray
    fitted_power: np.ndarray
    relative_profile: np.ndarray
    sigma: float
    fit: Mapping
    provenance: Mapping

    def __post_init__(self):
        raw = np.asarray(self.raw_readouts)
        n = raw.shape[-1] if raw.ndim == 2 else 0
        if not n or not raw.shape[0] or raw.dtype.kind != 'c':
            raise ValueError('Calibration requires complex (measurement,x) readouts')
        if np.shape(self.readout_images) != raw.shape:
            raise ValueError('Calibration readout-image shape mismatch')
        for name in ('raw_readouts', 'readout_images', 'mean_magnitude', 'observed_power',
                     'fitted_power', 'relative_profile'):
            value = np.asarray(getattr(self, name))
            if not np.isfinite(value).all() or (name not in ('raw_readouts','readout_images') and value.shape != (n,)):
                raise ValueError('Calibration arrays must be finite and shape-compatible')
            object.__setattr__(self, name, _readonly(value))
        if (np.any(self.fitted_power <= 0) or np.any(self.relative_profile <= 0) or
                not np.isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError('Calibration power, relative profile and sigma must be positive')
        object.__setattr__(self, 'fit', MappingProxyType(dict(self.fit)))
        object.__setattr__(self, 'provenance', MappingProxyType(dict(self.provenance)))


def peripheral_noise(kspace: CartesianKSpace, *, fraction: float = .10) -> NoiseMeasurements:
    """Approximate noise with the outermost measured (z,y) readouts by radius.

    Matches the historical brain selection: normalized encoding-index radius,
    upper-quantile selection (including ties), alternating calibration/held-out
    coordinates. Signal contamination is possible; held-out agreement cannot
    prove its absence. Full x readouts are retained; absent lines are excluded.
    """
    if not isinstance(kspace, CartesianKSpace):
        raise TypeError('peripheral_noise requires CartesianKSpace')
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('Peripheral fraction must be between 0 and 1')
    z, y = kspace.measured_mask.shape
    zz, yy = np.indices((z, y))
    radius = np.sqrt(((zz-z//2)/(z/2))**2 + ((yy-y//2)/(y/2))**2)
    cutoff = float(np.quantile(radius[kspace.measured_mask], 1-fraction))
    outer = np.argwhere(kspace.measured_mask & (radius >= cutoff))
    calibration, heldout = outer[::2], outer[1::2]
    if len(calibration) < 2 or len(heldout) < 1:
        raise ValueError('Too few measured peripheral lines for calibration and held-out checks')
    digest = hashlib.sha256(kspace.data.tobytes()).hexdigest()
    return NoiseMeasurements(readouts=kspace.data[calibration[:,0],calibration[:,1]],
        source_id=digest, metadata={'origin': 'peripheral_proxy', 'compatibility_checked': True,
        'matched_acquisition_sha256': kspace.metadata.get('source_sha256'),
        'source_array_sha256': digest,
        'source_mask_sha256': hashlib.sha256(kspace.measured_mask.tobytes()).hexdigest(),
        'outer_fraction_requested': fraction,
        'radius_cutoff': cutoff, 'selection': 'upper radial quantile including ties; interleaved split',
        'calibration_coordinates_zy': calibration.tolist(), 'heldout_coordinates_zy': heldout.tolist(),
        'warning': 'Approximate noise: peripheral signal/artifacts may bias profile and SNR scale; held-out rows share this risk'})


def snraware_noise(kspace: CartesianKSpace, noise: NoiseMeasurements | None = None) -> NoiseMeasurements:
    """Use supplied calibration; otherwise use the user-authorized peripheral proxy.

    This is a preparation policy, not SNRAware inference. Invalid supplied noise
    is not silently replaced; calibrate_noise will reject unsupported provenance.
    """
    return peripheral_noise(kspace) if noise is None else noise


def calibrate_noise(noise: NoiseMeasurements, *, excluded_bins: tuple[int, ...] = ()) -> NoiseCalibration:
    """Fit the transferred broad power profile and calculate unfiltered scaling.

    Requires dedicated RF-off evidence, an identified peripheral proxy or explicitly
    supplied exploratory calibration with preprocessing confirmation.
    Excluded bins affect only the broad fit; no EMI subtraction, demeaning,
    Gaussian weights or background rescaling is performed.
    """
    from .profile import fit_profile

    if not isinstance(noise, NoiseMeasurements):
        raise TypeError('calibrate_noise requires NoiseMeasurements')
    origin = noise.metadata.get('origin')
    if origin not in ('dedicated_rf_off', 'peripheral_proxy', 'supplied_exploratory') or not noise.metadata.get('compatibility_checked'):
        raise ValueError('Noise requires verified compatibility and dedicated RF-off or proxy provenance')
    if origin == 'supplied_exploratory' and not noise.metadata.get('preprocessing_confirmation'):
        raise ValueError('Supplied calibration requires explicit preprocessing confirmation')
    if origin == 'dedicated_rf_off' and not noise.metadata.get('rf_off_evidence'):
        raise ValueError('Dedicated noise requires RF-off source evidence')
    readouts = centered_transform(noise.readouts, (-1,), inverse=True)
    fit = fit_profile(np.abs(readouts), excluded_bins=excluded_bins)
    power = np.asarray(fit['power'])
    amplitude = np.sqrt(power/2)
    q = amplitude / amplitude.mean()
    sigma = float(np.sqrt(np.mean(np.abs(readouts/q)**2)/2))
    return NoiseCalibration(noise.readouts, readouts, np.mean(np.abs(readouts), axis=0),
        np.mean(np.abs(readouts)**2, axis=0), power, q, sigma, fit,
        {**noise.metadata, 'noise_source_id': noise.source_id,
         'noise_array_sha256': hashlib.sha256(noise.readouts.tobytes()).hexdigest(),
         'filtering': None, 'demeaning': False, 'scale_definition': 'sqrt(mean(abs(RO_IFFT(noise)/q)**2)/2)',
         'assumptions': 'matched receiver/preprocessing, zero-mean circular noise, independent encoded readouts; Cartesian unitary FFT with measured-support propagation'})


def reconstruct_snr_fft(kspace: CartesianKSpace, calibration: NoiseCalibration) -> ProcessingResult:
    """Correct profile then reconstruct full/zero-filled Cartesian data in SNR units.

    Input arrays/geometry/mask are preserved. Output is complex128; inference
    preparation may explicitly cast later. No Gaussian filtering is available.
    """
    _validate_fft_calibration(kspace, calibration)
    # RO inverse followed by y/z inverse is equivalent to the full corrected
    # readout FFT -> 3D inverse path, without the redundant pair of x transforms.
    ro = centered_transform(kspace.data, (-1,), inverse=True) / calibration.relative_profile
    acquired_fraction = float(kspace.measured_mask.mean())
    support_gain = float(np.sqrt(acquired_fraction))
    sigma_image = calibration.sigma * support_gain
    image = centered_transform(ro, (0, 1), inverse=True) / sigma_image
    record = {**calibration.provenance, 'sigma_image': sigma_image,
              'sigma_readout': calibration.sigma, 'support_gain': support_gain,
              'profile_fit': dict(calibration.fit), 'method': 'noise_profile_snr_fft',
              'units': 'SNR', 'filtering': None, 'fully_sampled': bool(kspace.measured_mask.all()),
              'sampling_treatment': 'fully_sampled' if acquired_fraction == 1 else 'zero_filled',
              'warning': calibration.provenance.get('warning'),
              'noise_correlation': 'Mask/profile correction can correlate voxels; unit component scale does not imply independent noise'}
    return ProcessingResult(non_denoised=ImageVolume(data=image, units='SNR',
        geometry=kspace.geometry, metadata={**kspace.metadata, 'normalization': record}),
        measured_mask=kspace.measured_mask,
        provenance={'reconstruction': {'method': 'fft', 'transform': 'centered_unitary',
                    'fully_sampled': bool(kspace.measured_mask.all()),
                    'acquired_fraction': acquired_fraction, 'acquired_readouts': int(kspace.measured_mask.sum()),
                    'total_readouts': kspace.measured_mask.size,
                    'sampling_treatment': record['sampling_treatment'],
                    'filtering': None, 'normalization': record}})


def _validate_fft_calibration(kspace, calibration):
    if not isinstance(kspace, CartesianKSpace) or not isinstance(calibration, NoiseCalibration):
        raise TypeError('Expected CartesianKSpace and NoiseCalibration')
    if kspace.data.shape[-1] != len(calibration.relative_profile):
        raise ValueError('Noise and imaging readout lengths differ')
    expected = calibration.provenance.get('matched_acquisition_sha256')
    if expected and expected != kspace.metadata.get('source_sha256'):
        raise ValueError('Noise calibration belongs to a different acquisition')
    if ('matched_acquisition_dataset' in calibration.provenance and
            calibration.provenance['matched_acquisition_dataset'] != kspace.metadata.get('source_dataset')):
        raise ValueError('Noise calibration belongs to a different acquisition dataset')
    if calibration.provenance.get('origin') == 'peripheral_proxy':
        if calibration.provenance.get('source_array_sha256') != hashlib.sha256(kspace.data.tobytes()).hexdigest():
            raise ValueError('Proxy calibration belongs to different k-space data')
        if calibration.provenance.get('source_mask_sha256') != hashlib.sha256(kspace.measured_mask.tobytes()).hexdigest():
            raise ValueError('Proxy calibration belongs to a different measured mask')


def normalize_fft_image(kspace: CartesianKSpace, original: ProcessingResult,
                        calibration: NoiseCalibration) -> ImageVolume:
    """Calibrate an existing plain FFT image, without running another transform.

    Readout profile division commutes with the y/z inverse transforms, so
    IFFT(k)/q equals IFFT of readout-profile-corrected k-space. POCS/CS images
    are rejected; their nonlinear propagation is not established by this identity.
    """
    _validate_fft_calibration(kspace,calibration)
    if (not isinstance(original,ProcessingResult) or
        original.provenance.get('reconstruction',{}).get('method')!='fft' or
        original.provenance.get('reconstruction',{}).get('normalization') or
        original.non_denoised.data.shape!=kspace.data.shape or
        not np.array_equal(original.measured_mask,kspace.measured_mask)):
        raise ValueError('Expected the unnormalized plain FFT result on the same measured grid')
    fraction=float(kspace.measured_mask.mean())
    sigma=calibration.sigma*float(np.sqrt(fraction))
    record={**calibration.provenance,'method':'noise_profile_snr_fft',
        'sigma_image':sigma,'sigma_readout':calibration.sigma,'support_gain':float(np.sqrt(fraction)),
        'profile_fit':dict(calibration.fit),'filtering':None,'demeaning':False,
        'profile_correction':True,'applied_to_existing_image':True,
        'fully_sampled':bool(kspace.measured_mask.all()),'acquired_fraction':fraction}
    return ImageVolume(data=original.non_denoised.data/calibration.relative_profile/sigma,
        units='SNR',geometry=original.non_denoised.geometry,
        metadata={**original.non_denoised.metadata,'normalization':record})


def reconstruct_snr_pocs(kspace: CartesianKSpace, calibration: NoiseCalibration, *,
                         max_iterations: int = 20, tolerance: float = .001) -> ProcessingResult:
    """Reconstruct profile-corrected PF data using matched or explicit supplied calibration.

    Correct the readout-image profile BEFORE POCS, restore absent readouts to
    zero and retain the original measured mask. Divide by the historical
    unfiltered sigma_readout * sqrt(measured fraction) estimate. Unlike plain
    FFT, this scale does not validate nonlinear noise propagation, spatially
    uniform component SD or Rayleigh magnitude statistics. No ROI determines
    calibration. No Gaussian filter is applied. Input arrays remain unchanged.
    """
    from ..reconstruction.pocs import reconstruct_pocs

    _validate_fft_calibration(kspace, calibration)
    if calibration.provenance.get('origin') not in ('dedicated_rf_off','supplied_exploratory'):
        raise ValueError('POCS normalization requires matched dedicated RF-off or explicit supplied calibration')
    if (calibration.provenance.get('origin')=='supplied_exploratory' and
            not calibration.provenance.get('preprocessing_confirmation')):
        raise ValueError('Supplied calibration requires explicit preprocessing confirmation')
    readout_image = centered_transform(kspace.data, (-1,), inverse=True)
    corrected = centered_transform(readout_image / calibration.relative_profile,
                                   (-1,)).astype(kspace.data.dtype)
    corrected[~kspace.measured_mask] = 0
    calibrated_input = CartesianKSpace(data=corrected, measured_mask=kspace.measured_mask,
        geometry=kspace.geometry, metadata=kspace.metadata)
    result = reconstruct_pocs(calibrated_input, max_iterations=max_iterations,
                              tolerance=tolerance)
    fraction = float(kspace.measured_mask.mean())
    sigma = calibration.sigma * float(np.sqrt(fraction))
    record = {**calibration.provenance, 'method':'noise_profile_snr_pocs',
        'sigma_image':sigma, 'sigma_readout':calibration.sigma,
        'support_gain':float(np.sqrt(fraction)), 'acquired_fraction':fraction,
        'profile_fit':dict(calibration.fit), 'profile_correction':True,
        'profile_correction_order':'before_pocs', 'filtering':None, 'demeaning':False,
        'scale_from_roi':False, 'reconstruction_recomputed':True,
        'calibrated_pocs':dict(result.provenance['reconstruction']['pocs']),
        'noise_propagation_validated':False,
        'warning':('Supplied exploratory calibration; POCS with historical measured-support scale; nonlinear noise propagation and Rayleigh magnitude statistics remain unvalidated'
                   if calibration.provenance.get('origin')=='supplied_exploratory' else
                   'RF-off calibrated POCS with historical measured-support scale; nonlinear noise propagation and Rayleigh magnitude statistics remain unvalidated')}
    image = ImageVolume(data=result.non_denoised.data/sigma, units='SNR',
        geometry=kspace.geometry, metadata={**kspace.metadata,'normalization':record})
    return ProcessingResult(non_denoised=image, measured_mask=kspace.measured_mask,
        provenance={'reconstruction':{**result.provenance['reconstruction'],
                                     'normalization':record}})
