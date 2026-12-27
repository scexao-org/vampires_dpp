import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from vampires_dpp.calib.calib_files import make_background_file
from vampires_dpp.calib.calibration import calibrate_file
from vampires_dpp.calib.linearity import (
    faint_source_factor,
    linearity_factor,
    load_linearity_curve,
    mean_signal_level,
)

from .test_photon_counting import SEED, _header

GAIN = 0.105  # e-/adu
QE_LOW = 0.6  # made-up response: 60% at low flux, approaching 100% at high flux


def _measured(true):
    return true * (1 - (1 - QE_LOW) * np.exp(-true / 10))


@pytest.fixture()
def curve_file(tmp_path):
    true = np.geomspace(0.01, 1000, 200)
    signal = _measured(true)
    tables = [
        pd.DataFrame({"camera": cam, "readmode": "slow", "signal": signal, "factor": true / signal})
        for cam in (1, 2)
    ]
    path = tmp_path / "linearity.csv"
    pd.concat(tables).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("photon_count", [False, True])
@pytest.mark.parametrize("true", [0.05, 1, 20, 200])
def test_calibrate_recovers_true_flux(tmp_path, curve_file, true, photon_count):
    rng = np.random.default_rng(SEED)
    shape = (400, 32, 32)
    bias = rng.normal(200, 3, shape[1:])
    back = bias + rng.normal(0, 0.22 / GAIN, shape)
    detected = rng.poisson(_measured(true), shape) + rng.normal(0, 0.22, shape)
    fits.writeto(tmp_path / "back.fits", np.rint(back).astype("uint16"), header=_header())
    sci = tmp_path / "sci.fits"
    fits.writeto(sci, np.rint(bias + detected / GAIN).astype("uint16"), header=_header())
    kwargs = {
        "back_filename": make_background_file(tmp_path / "back.fits"),
        "photon_count": photon_count,
        "force": True,
    }
    before = calibrate_file(sci, **kwargs)
    after = calibrate_file(sci, linearity_filename=curve_file, **kwargs)
    exptime = after[0].header["EXPTIME"]
    assert after[0].header["LINCORR"] and not before[0].header["LINCORR"]
    assert np.isclose(np.nanmean(before[0].data) * exptime, _measured(true), rtol=0.03, atol=0.003)
    assert np.isclose(np.nanmean(after[0].data) * exptime, true, rtol=0.03, atol=0.003)
    # data and errors are scaled together
    ratio = after[0].header["LINMED"]
    assert np.isclose(np.nanmedian(after["ERR"].data / before["ERR"].data), ratio, rtol=0.01)


def test_factor_outside_curve_uses_closest_point():
    signal, factor = np.array([0.1, 1.0, 100.0]), np.array([2.0, 1.5, 1.0])
    out = linearity_factor(np.array([-0.3, 0.01, 1, 500]), signal, factor)
    assert out.dtype == np.float32
    assert np.allclose(out, [2, 2, 1.5, 1])


def _star(flux, shape=(121, 121)):
    """Synthetic PSF with a core and a halo"""
    y, x = np.indices(shape) - np.array(shape)[:, None, None] // 2
    r = np.hypot(y, x)
    core, halo = (1 + (r / 2) ** 2) ** -2.5, 1 / (1 + (r / 8) ** 2.3)
    return flux * (core / core.sum() + halo / halo.sum()) / 2, r, x


def _correct(measured, num_frames, rng):
    """Mean of a cube with Poisson and read noise after the linearity correction"""
    grid = np.geomspace(1e-4, 1e5, 500)
    read_var = 0.02
    noise = rng.normal(0, np.sqrt(read_var / num_frames), measured.shape)
    mean_signal = rng.poisson(measured * num_frames) / num_frames + noise
    level = mean_signal_level(mean_signal, read_var, num_frames)
    return mean_signal * linearity_factor(level, _measured(grid), grid / _measured(grid))


@pytest.mark.parametrize("num_frames", [20, 1000])
@pytest.mark.parametrize("flux", [1e3, 1e5])
def test_correction_does_not_depend_on_brightness(flux, num_frames):
    rng = np.random.default_rng(SEED)
    true, r, x = _star(flux)
    out = np.mean([_correct(_measured(true), num_frames, rng) for _ in range(50)], axis=0)
    for inner, outer in ((0, 5), (5, 20), (20, 60)):
        ring = (r >= inner) & (r < outer)
        assert np.isclose(out[ring].sum(), true[ring].sum(), rtol=0.04)


@pytest.mark.parametrize("contrast", [3e-4, 3e-3])
def test_correction_recovers_companions(contrast):
    rng = np.random.default_rng(SEED)
    star, _, x = _star(3e4)
    companion = contrast * np.roll(_star(3e4)[0], 30, axis=1)
    aperture = np.hypot(*(np.indices(star.shape) - np.array([60, 90])[:, None, None])) < 5
    flux = [
        np.mean([_correct(_measured(true), 20, rng)[aperture].sum() for _ in range(200)])
        for true in (star + companion, star)
    ]
    assert np.isclose(flux[0] - flux[1], companion[aperture].sum(), rtol=0.1)


@pytest.mark.parametrize("halo", [0.01, 0.3, 3, 30, 300])
def test_faint_source_factor(halo):
    grid = np.geomspace(1e-3, 1e4, 300)
    curve = _measured(grid), grid / _measured(grid)
    source = 0.01 * halo
    measured = _measured(halo + source) - _measured(halo)
    assert np.isclose(measured * faint_source_factor(_measured(halo), *curve), source, rtol=0.01)


def test_faint_source_factor_outside_curve():
    signal, factor = np.array([0.1, 1.0, 100.0]), np.array([2.0, 1.5, 1.0])
    out = faint_source_factor(np.array([-0.3, 0.01, 500]), signal, factor)
    assert np.allclose(out, [2, 2, 1])


def test_signal_level_uses_smallest_possible_area():
    mean_signal = np.zeros((101, 101))
    mean_signal[50, 50] = 1000
    mean_signal[10, 10] = np.nan
    level = mean_signal_level(mean_signal, 0.05, 20)
    assert level[50, 50] == 1000
    assert np.all(np.isfinite(level))
    assert level[90, 90] < 0.1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"camera": [1, 1]}, "at least two points"),
        ({"readmode": ["fast", "fast"]}, "at least two points"),
        ({"factor": [-1.0, 1.0]}, "positive"),
        ({"signal": [1.0, 1.1], "factor": [2.0, 1.0]}, "increasing"),
    ],
)
def test_bad_curves_raise(tmp_path, change, message):
    table = {
        "camera": [2, 2],
        "readmode": ["slow", "slow"],
        "signal": [1.0, 10.0],
        "factor": [1.5, 1.0],
    }
    path = tmp_path / "bad.csv"
    pd.DataFrame(table | change).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_linearity_curve(path, _header())


def test_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"camera": [2], "signal": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="readmode, factor"):
        load_linearity_curve(path, _header())
