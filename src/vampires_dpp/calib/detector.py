"""Look up the gain, the read noise, and the signal per pixel in the data themselves.

This is best-effort code. `vampires_dpp.pipeline.config.CalibrateConfig` describes how to use it and
what is still to do.
"""

from collections.abc import Sequence
from os import PathLike

import bottleneck as bn
import numpy as np
import pandas as pd
from astropy.io import fits
from numpy.typing import NDArray

from vampires_dpp.calib.calib_files import match_calib_file
from vampires_dpp.calib.photon_counting import rounding_variance
from vampires_dpp.headers import fix_header
from vampires_dpp.util import load_fits

__all__ = ("detector_summary", "peak_spacing_gain")

BIN_EDGES = np.arange(-50, 500, 0.1)  # adu


def peak_spacing_gain(counts: NDArray, noise_variance: float, default_gain: float) -> float:
    """Gain [e-/adu] from the spacing of the electron peaks in a histogram of faint data.

    The histogram repeats with every photoelectron, so its Fourier transform has a maximum at the
    gain. The read noise damps high frequencies, which moves the maximum, and is divided out.

    Parameters
    ----------
    counts : NDArray
        Histogram of background-subtracted values with the edges ``BIN_EDGES``
    noise_variance : float
        Mean variance of the read noise [adu^2]
    default_gain : float
        The gain is searched between half and twice this value

    Returns
    -------
    float
        The gain, or NaN if the peaks are not resolved
    """
    total = np.sum(counts)
    if total == 0:
        return np.nan
    centers = (BIN_EDGES[1:] + BIN_EDGES[:-1]) / 2
    gains = np.linspace(0.5, 2, 751) * default_gain
    phase = 2 * np.pi * gains[:, None] * centers
    amplitude = np.hypot(np.cos(phase) @ counts, np.sin(phase) @ counts) / total
    peak = np.argmax(amplitude)
    # random values have an amplitude of ~1/sqrt(N)
    if amplitude[peak] < max(5 / np.sqrt(total), 3 * np.median(amplitude)):
        return np.nan
    offset = gains / gains[peak] - 1
    near = np.abs(offset) < 0.04
    log_amplitude = np.log(amplitude) + 2 * (np.pi * gains) ** 2 * noise_variance
    curvature, slope, _ = np.polyfit(offset[near], log_amplitude[near], 2)
    if curvature >= 0:
        return np.nan
    return gains[peak] * (1 - slope / (2 * curvature))


def detector_summary(
    filenames: Sequence[PathLike], calib_table: pd.DataFrame, max_files: int = 20
) -> dict:
    """Measure the detector properties from raw qCMOS files of one camera and readout mode.

    Parameters
    ----------
    filenames : Sequence[PathLike]
        Raw data cubes. If there are more than ``max_files``, evenly spaced ones are used.
    calib_table : pd.DataFrame
        Header table of the calibration files, which has to include matching backgrounds
    max_files : int
        Maximum number of files to load

    Returns
    -------
    dict
        ``gain`` and ``gain_err`` in e-/adu from the electron peaks (NaN if they are not resolved),
        ``header_gain`` from the raw FITS header, ``default_gain`` of the pipeline, ``read_noise``
        (median, in adu), ``frac_rounded`` (pixels in which photon counting lowers the noise),
        ``signal`` (map of the mean signal in adu/pix/frame), ``num_files``, and ``num_frames`` (per
        file)
    """
    filenames = list(filenames)
    index = np.unique(np.linspace(0, len(filenames) - 1, max_files).astype(int))
    counts, variances, signals, num_frames = [], [], [], []
    for path in (filenames[i] for i in index):
        cube, header = load_fits(path, header=True)
        if "U_DETMOD" not in header:
            msg = "the detector properties can only be measured for the qCMOS detectors"
            raise ValueError(msg)
        header_gain = header.get("GAIN", np.nan)
        default_gain = fix_header(header)["GAIN"]
        back_path = match_calib_file(path, calib_table)["backfile"]
        if back_path is None:
            msg = f"could not find a background file for {path}"
            raise ValueError(msg)
        with fits.open(back_path) as hdul:
            cube = cube.astype("f4") - hdul[0].data
            noise = hdul["ERR"].data.astype("f4")
        signal = bn.nanmean(cube, axis=0)
        # quiet pixels with a few photoelectrons in each frame
        few = (signal > 10 * noise) & (signal < 40 * noise) & (noise < bn.nanmedian(noise))
        counts.append(np.histogram(cube[:, few], BIN_EDGES)[0])
        variances.append(noise[few] ** 2)
        signals.append(signal)
        num_frames.append(len(cube))

    counts = np.array(counts)
    variance = np.mean(np.concatenate(variances)) if np.any(counts) else np.nan
    gain = peak_spacing_gain(counts.sum(0), variance, default_gain)
    # jackknife over the files
    others = [peak_spacing_gain(counts.sum(0) - one, variance, default_gain) for one in counts]
    gain_err = np.std(others) * np.sqrt(len(others) - 1) if len(others) > 1 else np.nan
    noise_electrons = noise * (gain if np.isfinite(gain) else default_gain)
    return {
        "gain": gain,
        "gain_err": gain_err,
        "header_gain": header_gain,
        "default_gain": default_gain,
        "read_noise": float(bn.nanmedian(noise)),
        "frac_rounded": float(np.mean(rounding_variance(noise_electrons) < noise_electrons**2)),
        "signal": bn.nanmean(np.array(signals), axis=0),
        "num_files": len(counts),
        "num_frames": int(np.median(num_frames)),
    }
