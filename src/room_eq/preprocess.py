"""Convert measured impulse responses to a common log-frequency grid."""

import numpy as np


def log_spectra(impulses, sample_rate, frequencies, fft_length, magnitude_floor):
    """Evaluate full-length rectangular-window spectra without smoothing."""
    if fft_length < impulses.shape[-1]:
        raise ValueError("FFT length would truncate the measured impulse responses")
    fft_hz = np.fft.rfftfreq(fft_length, 1 / sample_rate)
    magnitudes = np.abs(np.fft.rfft(impulses, n=fft_length, axis=-1))
    db = 20 * np.log10(np.maximum(magnitudes, magnitude_floor))
    return np.stack([np.interp(frequencies, fft_hz, row) for row in db])


def fractional_octave_spectra(impulses, sample_rate, frequencies, fft_length, magnitude_floor, fraction):
    """Power-average each spectrum over a 1/fraction-octave band per frequency.

    Each output point is the mean FFT power over bins within
    f * 2**(+-1 / (2 * fraction)). Bands narrower than one bin use the
    nearest bin. The result is returned in dB.
    """
    if fft_length < impulses.shape[-1]:
        raise ValueError("FFT length would truncate the measured impulse responses")
    if fraction <= 0:
        raise ValueError("Expected a positive octave fraction")
    fft_hz = np.fft.rfftfreq(fft_length, 1 / sample_rate)
    power = np.abs(np.fft.rfft(impulses, n=fft_length, axis=-1)) ** 2
    cumulative = np.concatenate((np.zeros((power.shape[0], 1)), np.cumsum(power, axis=-1)), axis=-1)
    frequencies = np.asarray(frequencies)
    half = 2 ** (1 / (2 * fraction))
    low = np.searchsorted(fft_hz, frequencies / half, side="left")
    high = np.searchsorted(fft_hz, frequencies * half, side="right")
    nearest = np.abs(fft_hz[None, :] - frequencies[:, None]).argmin(axis=1)
    empty = high <= low
    low = np.where(empty, nearest, low)
    high = np.where(empty, nearest + 1, high)
    mean_power = (cumulative[:, high] - cumulative[:, low]) / (high - low)
    return 10 * np.log10(np.maximum(mean_power, magnitude_floor**2))
