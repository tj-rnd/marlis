"""Estimate flip angles and shim corrections from same-polarity SPGR echoes."""

import numpy as np


def analyze_spgr(
    data, *, fov, dwell, effective_dwell, te_1, te_2, tr_2_factor, flip_angle_deg,
    projection_axes, rf_amp_max_hz, shim_offsets, gamma_hz_per_t,
    discard_repetitions=8, snr_threshold=2.0, signal_phase_sign=-1,
):
    """Analyze complex samples with dimensions axis, repetition, echo, sample.

    Echoes are ordered short TR/TE1, long TR/TE1 and long TR/TE2. Positions
    and FOV are in metres, times in seconds, RF scale in Hz per output
    unit and shim gradients in mT/m. The signal convention is
    exp(sign * 2j * pi * (k * position + offset_hz * time)).
    """
    samples = np.asarray(data)
    axes = tuple(projection_axes)
    if not axes or any(axis not in ("x", "y", "z") for axis in axes) or len(set(axes)) != len(axes):
        raise ValueError("Choose distinct projection axes x, y, z.")
    if samples.ndim != 4 or samples.shape[0] != len(axes) or samples.shape[2] != 3 or samples.shape[3] == 0:
        raise ValueError("Expected data with dimensions axis, repetition, 3 echoes, sample.")
    if (not isinstance(discard_repetitions, (int, np.integer)) or isinstance(discard_repetitions, (bool, np.bool_))
            or discard_repetitions < 0 or samples.shape[1] - discard_repetitions < 2):
        raise ValueError("Keep at least two repetitions for the SNR estimate.")
    if signal_phase_sign not in (-1, 1) or isinstance(signal_phase_sign, (bool, np.bool_)):
        raise ValueError("Signal phase sign must be -1 or +1.")
    positive = (fov, dwell, effective_dwell, te_1, te_2, tr_2_factor, flip_angle_deg,
                rf_amp_max_hz, gamma_hz_per_t, snr_threshold)
    if (not np.all(np.isfinite(positive)) or min(positive) <= 0
            or te_2 <= te_1 or tr_2_factor <= 1 or flip_angle_deg >= 90):
        raise ValueError("Require positive acquisition values, TE2 > TE1, TR2 > TR1 and flip angle below 90 deg.")
    shim_offsets = np.asarray(shim_offsets, dtype=float)
    if shim_offsets.shape != (3,) or not np.all(np.isfinite(shim_offsets)):
        raise ValueError("Shim offsets must contain three finite values in XYZ order.")
    if not np.issubdtype(samples.dtype, np.number) or not np.all(np.isfinite(samples)):
        raise ValueError("Acquired samples must be finite numbers.")

    n_samples = samples.shape[-1]
    reconstruction_fov = fov * dwell / effective_dwell
    position = (np.arange(n_samples) - n_samples // 2) * reconstruction_fov / n_samples
    transform = np.fft.ifft if signal_phase_sign == -1 else np.fft.fft
    centred_samples = np.fft.ifftshift(samples.astype(np.complex128, copy=False), axes=-1)
    profiles = np.fft.fftshift(transform(centred_samples, axis=-1, norm="ortho"), axes=-1)
    # Align the reconstruction grid with ADC sample centres at the measured dwell.
    read_amplitude = 1 / (fov * dwell)
    centre_shift = read_amplitude * n_samples * (effective_dwell - dwell) / 2
    k_offset = (n_samples // 2 - (n_samples - 1) / 2) / reconstruction_fov + centre_shift
    profiles *= np.exp(-signal_phase_sign * 2j * np.pi * k_offset * position)

    used = profiles[:, discard_repetitions:]
    mean = np.mean(used, axis=1)
    noise = np.std(used, axis=1, ddof=1)
    roundoff = max(np.finfo(float).tiny, np.max(np.abs(mean)) * n_samples * np.finfo(float).eps)
    snr = np.abs(mean) / np.maximum(noise, roundoff)
    flip_deg = np.full((len(axes), n_samples), np.nan)
    phase = np.full_like(flip_deg, np.nan)
    phase_fit = np.full_like(flip_deg, np.nan)
    axis_flip_deg, shim_corrections, fit_rms, fit_points = [], [], [], []
    phase_to_hz = signal_phase_sign / (2 * np.pi * (te_2 - te_1))

    for index in range(len(axes)):
        short_te1, long_te1 = np.abs(mean[index, :2])
        ratio = np.divide(long_te1, short_te1, out=np.full(n_samples, np.nan), where=short_te1 > 0)
        cosine = np.divide(tr_2_factor * ratio - 1, tr_2_factor - ratio,
                           out=np.full(n_samples, np.nan), where=np.abs(tr_2_factor - ratio) > 1e-12)
        valid_flip = (np.min(snr[index, :2], axis=0) >= snr_threshold) & (cosine >= 0) & (cosine <= 1)
        flip_deg[index, valid_flip] = np.rad2deg(np.arccos(cosine[valid_flip]))
        axis_flip_deg.append(float(np.mean(flip_deg[index, valid_flip])) if valid_flip.sum() >= 3 else None)

        cross = used[index, :, 2] * used[index, :, 1].conj()
        circular_mean = np.mean(np.exp(1j * np.angle(cross)), axis=0)
        valid_phase = (np.min(snr[index, 1:], axis=0) >= snr_threshold) & (np.abs(circular_mean) > 1e-12)
        indices = np.flatnonzero(valid_phase)
        regions = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        region = max(regions, key=len)
        fit_points.append(len(region))
        if len(region) < 3:
            shim_corrections.append(None)
            fit_rms.append(None)
            continue

        phase[index, region] = np.unwrap(np.angle(circular_mean[region]))
        slope, intercept = np.polyfit(position[region], phase[index, region], 1)
        phase_fit[index, region] = slope * position[region] + intercept
        shim_corrections.append(float(-slope * phase_to_hz / gamma_hz_per_t * 1e3))
        fit_rms.append(float(np.sqrt(np.mean((phase[index, region] - phase_fit[index, region]) ** 2))))

    mean_flip = float(np.mean(axis_flip_deg)) if all(value is not None for value in axis_flip_deg) else None
    rf_proposal = rf_amp_max_hz * mean_flip / flip_angle_deg if mean_flip is not None and mean_flip > 0 else None
    shim_proposal = None
    if all(correction is not None for correction in shim_corrections):
        shim_proposal = shim_offsets.tolist()
        for axis, correction in zip(axes, shim_corrections):
            shim_proposal["xyz".index(axis)] += correction

    summary = dict(
        proposed=dict(rf_amp_max_hz=rf_proposal, shim_offsets=shim_proposal),
        previous=dict(rf_amp_max_hz=float(rf_amp_max_hz), shim_offsets=shim_offsets.tolist()),
        mean_flip_deg=mean_flip, axis_flip_deg=axis_flip_deg, shim_corrections_mT_per_m=shim_corrections,
        phase_fit_rms_rad=fit_rms, phase_fit_points=fit_points,
        update_ready=rf_proposal is not None and shim_proposal is not None,
    )
    return dict(summary=summary, profiles=profiles, mean=mean, position_m=position,
                flip_deg=flip_deg, phase=phase, phase_fit=phase_fit, snr=snr)
