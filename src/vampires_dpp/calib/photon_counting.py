"""Photon counting (rounding to whole photoelectrons) for the low read noise qCMOS detectors.

This is best-effort code. `vampires_dpp.pipeline.config.CalibrateConfig` describes how to use it and
what is still to do.
"""

import numpy as np
import pandas as pd
from astropy.io import fits
from loguru import logger
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

__all__ = ("check_photon_counting", "round_photons", "rounding_variance", "warn_fast_readout")


def rounding_variance(sigma: ArrayLike, kmax: int = 10) -> NDArray:
    """Variance [e-^2] left over after rounding a signal with Gaussian read noise.

    Rounding an integer number of electrons plus Gaussian noise gives the true number plus an
    integer error k, whose distribution is symmetric about 0 (i.e., rounding is unbiased).

    Parameters
    ----------
    sigma : ArrayLike
        RMS read noise in electrons
    kmax : int
        Largest integer error to consider. The default is accurate for sigma < ~2 e-.
    """
    sigma = np.asarray(sigma, dtype="f8")
    # E[k^2] = 2 * sum_k k^2 P(k) = 2 * sum_k (2k - 1) P(noise > k - 1/2)
    variance = np.zeros_like(sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(1, kmax + 1):
            variance += 2 * (2 * k - 1) * ndtr(-(k - 0.5) / sigma)
    return variance


def round_photons(electrons: NDArray, sigma: ArrayLike) -> tuple[NDArray, NDArray]:
    """Round to whole photoelectrons in-place, only in pixels where that lowers the noise.

    Pixels where rounding would *increase* the variance (Gaussian read noise above ~0.29 e-) are
    left unchanged. Negative values are deliberately not clipped, because clipping would bias the
    average of many frames.

    Parameters
    ----------
    electrons : NDArray
        Background-subtracted data in electrons, *before* flat-fielding or any interpolation, with
        time along the first axis. Modified in-place.
    sigma : ArrayLike
        RMS read noise in electrons, either a scalar or a per-pixel map

    Returns
    -------
    tuple[NDArray, NDArray]
        The per-pixel read variance [e-^2] that applies to the data afterwards, and the mask of
        pixels that were rounded
    """
    sigma = np.broadcast_to(np.asarray(sigma, dtype="f8"), electrons.shape[-2:])
    var_round = rounding_variance(sigma)
    rounded = var_round < sigma**2  # False for NaN
    np.rint(electrons, out=electrons, where=rounded)
    return np.where(rounded, var_round, sigma**2), rounded


def check_photon_counting(header: fits.Header, back_filename) -> None:
    """Raise if photon counting is not possible for this file.

    The EMCCDs need a different (threshold) method, and without a background file there is no
    per-pixel bias, so the values would not be centered on whole electrons.
    """
    if "U_EMGAIN" in header:
        msg = "photon counting is only implemented for the qCMOS detectors, not the EMCCDs"
        raise ValueError(msg)
    if back_filename is None:
        msg = "photon counting needs a background file for the bias of each pixel"
        raise ValueError(msg)


def warn_fast_readout(table: pd.DataFrame) -> int:
    """Log one warning if any input file was taken in the "fast" readout mode.

    The read noise in "fast" mode (~0.4 e-) is too high for rounding to help, so nearly all pixels
    are left as they are.

    Returns
    -------
    int
        The number of "fast" files
    """
    if "U_DETMOD" not in table:
        return 0
    num_fast = int((table["U_DETMOD"].astype(str).str.strip().str.lower() == "fast").sum())
    if num_fast > 0:
        logger.warning(
            f"Photon counting assumes 'slow' readout, but {num_fast} of {len(table)} input files "
            "are 'fast' (read noise ~0.4 e-). Rounding would add noise there, so pixels with read "
            "noise above ~0.29 e- are left unchanged; check PHOTFRAC in the output headers."
        )
    return num_fast
