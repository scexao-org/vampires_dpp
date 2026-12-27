"""Detector non-linearity correction from a measured response curve.

This is best-effort code. `vampires_dpp.pipeline.config.CalibrateConfig` describes how to use it and
what is still to do.
"""

from os import PathLike

import numpy as np
import pandas as pd
from astropy.io import fits
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import gaussian_filter

__all__ = ("faint_source_factor", "linearity_factor", "load_linearity_curve", "mean_signal_level")

CURVE_COLUMNS = ("camera", "readmode", "signal", "factor")
SCALES = (16, 8, 4, 2, 1)  # sizes of the areas to average the signal over (Gaussian sigma in pix)
MAX_ERROR = 0.3  # largest relative error of the mean signal of an area or pixel


def load_linearity_curve(filename: PathLike, header: fits.Header) -> tuple[NDArray, NDArray]:
    """Load the response curve for the camera and readout mode of the given header.

    The file is a CSV table with one row per point on the curve, and these columns

    - ``camera``: 1 or 2
    - ``readmode``: "slow" or "fast"
    - ``signal``: *measured* mean signal in e-/pix/frame (background-subtracted, not e-/s or adu)
    - ``factor``: true signal / measured signal

    Parameters
    ----------
    filename : PathLike
        CSV file
    header : fits.Header
        Header of the data that will be corrected

    Returns
    -------
    tuple[NDArray, NDArray]
        The measured signal, in increasing order, and the factor
    """
    if "U_DETMOD" not in header:
        msg = "linearity correction is only implemented for the qCMOS detectors, not the EMCCDs"
        raise ValueError(msg)
    table = pd.read_csv(filename, comment="#", skipinitialspace=True)
    missing = [col for col in CURVE_COLUMNS if col not in table]
    if missing:
        msg = f"{filename} is missing the column(s) {', '.join(missing)}"
        raise ValueError(msg)

    camera, readmode = int(header["U_CAMERA"]), header["U_DETMOD"].strip().lower()
    mask = (table["camera"] == camera) & (table["readmode"].str.strip().str.lower() == readmode)
    curve = table[mask].sort_values("signal")
    signal, factor = curve["signal"].to_numpy("f8"), curve["factor"].to_numpy("f8")
    if len(curve) < 2:
        msg = f"{filename} needs at least two points for camera {camera} in '{readmode}' mode"
        raise ValueError(msg)
    if not (np.all(np.isfinite(signal * factor)) and signal[0] > 0 and np.all(factor > 0)):
        msg = f"signal and factor in {filename} must be positive, finite numbers"
        raise ValueError(msg)
    # each measured signal has to correspond to a single true signal
    if np.any(np.diff(signal) <= 0) or np.any(np.diff(signal * factor) <= 0):
        msg = f"signal and signal * factor in {filename} must both be strictly increasing"
        raise ValueError(msg)
    return signal, factor


def mean_signal_level(mean_signal: NDArray, read_variance: ArrayLike, num_frames: int) -> NDArray:
    """Estimate the signal in each pixel from the smallest area that has enough counts.

    A file with few frames does not measure the mean signal of a faint pixel well, and a correction
    that follows its noise biases the flux. Each pixel uses its own mean if it is measured well
    enough for its counts, read noise, and number of frames. Otherwise, it uses the mean of its
    surroundings, with the area as small as the counts allow. The pixel itself is left out of its
    surroundings, so that its noise does not affect its own correction.

    Parameters
    ----------
    mean_signal : NDArray
        Mean of a background-subtracted cube along time in e-/pix/frame
    read_variance : ArrayLike
        Variance of the read noise in e-^2, either a scalar or a per-pixel map
    num_frames : int
        Number of frames in the cube

    Returns
    -------
    NDArray
        Signal in e-/pix/frame
    """

    def is_precise(signal, num_values):
        variance = (np.maximum(signal, 0) + read_variance) / num_values
        return (signal > 0) & (variance < (MAX_ERROR * signal) ** 2)

    good = np.isfinite(mean_signal)
    data = np.where(good, mean_signal, 0).astype("f8")
    level = None
    for sigma in SCALES:
        offsets = np.arange(-4 * sigma, 4 * sigma + 1)
        center = 1 / np.sum(np.exp(-(offsets**2) / (2 * sigma**2))) ** 2  # weight of the pixel
        total = gaussian_filter(data, sigma) - center * data
        weight = gaussian_filter(good.astype("f8"), sigma) - center * good
        surroundings = np.divide(total, weight, out=np.zeros_like(total), where=weight > 1e-6)
        if level is None:
            level = surroundings
        else:
            num_pixels = 4 * np.pi * sigma**2
            level = np.where(is_precise(level, num_pixels * num_frames), surroundings, level)
    # the second condition is for bright pixels in faint surroundings, with half the error so that
    # noise peaks do not count
    own = is_precise(level, num_frames) | is_precise(data, num_frames / 4)
    return np.where(good & own, data, level)


def linearity_factor(level: NDArray, signal: ArrayLike, factor: ArrayLike) -> NDArray:
    """Interpolate the response curve in the logarithm of the signal.

    The response depends on the flux and not on the noisy value of one read, so all frames of a
    pixel share a factor. Outside of the measured curve the factor of the closest point is used.

    Parameters
    ----------
    level : NDArray
        Measured signal of each pixel in e-/pix/frame, see `mean_signal_level`
    signal, factor : ArrayLike
        Response curve, see `load_linearity_curve`

    Returns
    -------
    NDArray
        Factor to multiply every frame with
    """
    # anything fainter than the curve (or negative) uses the first point
    log_signal = np.log(np.maximum(level, signal[0]))
    return np.interp(log_signal, np.log(signal), factor).astype("f4")


def faint_source_factor(level: ArrayLike, signal: ArrayLike, factor: ArrayLike) -> NDArray:
    """Factor for the flux of a faint source on top of brighter light, e.g., the halo of a star.

    Use this after the PSF subtraction, or for polarized light, if the data were calibrated without
    the linearity correction. A faint source only adds a small signal to the halo, so its flux
    follows the slope of the response at the level of the halo, and not the factor of the halo.

    Parameters
    ----------
    level : ArrayLike
        Measured signal of the halo in e-/pix/frame, before the PSF subtraction
    signal, factor : ArrayLike
        Response curve, see `load_linearity_curve`

    Returns
    -------
    NDArray
        Factor to multiply the flux of the source with
    """
    # slope of the true signal against the measured signal between -10% and +10%; levels below the
    # curve (or negative) use its first factor
    level = np.maximum(level, signal[0] / 2)
    low, high = 0.9 * level, 1.1 * level
    true_low, true_high = (x * linearity_factor(x, signal, factor) for x in (low, high))
    return (true_high - true_low) / (high - low)
