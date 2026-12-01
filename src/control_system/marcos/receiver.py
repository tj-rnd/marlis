"""Reception routines adapted from MaRGE MRIBLANKSEQ; see LICENSE-MaRGE.

rxGateSync and decimate preserve the reference formulas, including PETRA's
prefix replacement and the FIR decimation offset. The optional FFT crop is from
MaRGE marge_utils.utils.decimate (RARE-PP). No extra smoothing is added.
"""
import numpy as np
from scipy import signal


def receiver_window(start_us, duration_us, raw_dwell_us, oversampling, extra_points, cic_points):
    """Return padded, CIC-shifted RX gate edges in microseconds."""
    start = start_us - (extra_points * oversampling - cic_points) * raw_dwell_us
    end = start_us + (extra_points * oversampling + cic_points) * raw_dwell_us + duration_us
    return start, end


def decimate(data_over, n_adc, oversampling, extra_points, option="PETRA", decimation_factor=None):
    """MaRGE decimation, returning flat useful samples; keep input unchanged."""
    factor = oversampling if decimation_factor is None else decimation_factor
    if not isinstance(factor, int) or factor < 1 or oversampling % factor:
        raise ValueError("FIR decimation factor must be a positive divisor of oversampling.")
    remaining = oversampling // factor
    data_over = np.asarray(data_over).copy()
    if option == "PETRA":
        data_over = data_over.reshape(n_adc, -1)
        data_over[:, :extra_points * oversampling] = data_over[:, extra_points * oversampling, None]
        data_over = data_over.ravel()
    elif option != "Normal":
        raise ValueError("Decimation option must be PETRA or Normal.")
    if factor > 1:
        data_decimated = signal.decimate(data_over[int((factor - 1) / 2):], factor,
                                         ftype="fir", zero_phase=True)
    else:
        data_decimated = data_over
    data_decimated = data_decimated.reshape(n_adc, -1)
    if remaining > 1:
        # MaRGE marge_utils.utils.decimate: FFT crop for the remaining reduction.
        length = (data_decimated.shape[1] // remaining) * remaining
        data_decimated = data_decimated[:, :length]
        data_decimated = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(data_decimated, axes=1), axis=1), axes=1)
        output_length = length // remaining
        if output_length % 2:
            raise ValueError("Native MaRGE FFT decimation requires an even output window length.")
        start = length // 2 - output_length // 2
        data_decimated = data_decimated[:, start:start + output_length]
        data_decimated = np.fft.ifftshift(np.fft.fft(np.fft.fftshift(data_decimated, axes=1), axis=1), axes=1)
    n_points = data_decimated.shape[1] - 2 * extra_points
    return data_decimated[:, extra_points:extra_points + n_points].ravel()
