import numpy as np
import pandas as pd
import pytest
import tomli
from astropy.io import fits
from loguru import logger

import vampires_dpp as dpp
from vampires_dpp.calib.calib_files import make_background_file
from vampires_dpp.calib.calibration import calibrate_file
from vampires_dpp.calib.photon_counting import round_photons, rounding_variance, warn_fast_readout
from vampires_dpp.headers import fix_header, set_gain
from vampires_dpp.pipeline.config import PipelineConfig

SEED = 20261227
RATE = 0.05  # e-/pix/frame


def _header(mode="slow"):
    hdr = fits.Header()
    hdr["U_CAMERA"] = 2
    hdr["U_DETMOD"] = mode
    hdr["D_IMRPAP"] = 0.0
    hdr["EXPTIME"] = 0.1
    hdr["FILTER01"] = "Open"
    hdr["FILTER02"] = "Halpha"
    hdr["RA"] = "04:55:45.8"
    hdr["DEC"] = "+30:33:04.3"
    hdr["RADESYS"] = "FK5"
    hdr["EQUINOX"] = 2000.0
    hdr["DATE-OBS"] = "2024-11-15"
    for key in ("UT", "UT-STR", "UT-END"):
        hdr[key] = "10:00:00.0"
    for key in ("HST", "HST-STR", "HST-END"):
        hdr[key] = "00:00:00.0"
    for key in ("MJD", "MJD-STR", "MJD-END"):
        hdr[key] = 60629.41667
    return hdr


def _simulate(tmp_path, mode, sigma, gain, rate=RATE):
    rng = np.random.default_rng(SEED)
    shape = (400, 48, 48)
    bias = rng.normal(200, 3, shape[1:])  # adu, per-pixel offsets
    read = rng.normal(0, sigma / gain, shape)
    back = np.rint(bias + read).astype("uint16")
    photons = rng.poisson(rate, shape)
    sci = np.rint(bias + photons / gain + rng.normal(0, sigma / gain, shape)).astype("uint16")
    fits.writeto(tmp_path / "back.fits", back, header=_header(mode))
    fits.writeto(tmp_path / "sci.fits", sci, header=_header(mode))
    return tmp_path / "sci.fits", make_background_file(tmp_path / "back.fits")


@pytest.mark.parametrize("sigma", [0.22, 0.4])
def test_rounding_variance(sigma):
    noise = np.random.default_rng(SEED).normal(0, sigma, 1_000_000)
    assert np.isclose(np.var(np.rint(noise)), rounding_variance(sigma), rtol=0.02)


def test_only_quiet_pixels_are_rounded():
    data = np.full((2, 1, 3), 1.3, dtype="f4")
    var, rounded = round_photons(data, np.array([[0.2, 0.4, np.nan]]))
    assert np.allclose(data, np.array([1, 1.3, 1.3]))
    assert np.array_equal(rounded, [[True, False, False]])
    assert np.isclose(var[0, 1], 0.16)


def test_calibrate_slow(tmp_path):
    sci, back = _simulate(tmp_path, "slow", 0.22, 0.105)
    lin = calibrate_file(sci, back_filename=back, force=True)
    cnt = calibrate_file(sci, back_filename=back, force=True, photon_count=True)
    t = cnt[0].header["EXPTIME"]
    e_lin, e_cnt = lin[0].data * t, cnt[0].data * t
    assert cnt[0].header["PHOTCNT"] and not lin[0].header["PHOTCNT"]
    assert cnt[0].header["PHOTFRAC"] > 0.95
    # same flux, lower noise
    assert np.isclose(np.nanmean(e_cnt), RATE, atol=0.005)
    assert np.isclose(np.nanmean(e_cnt), np.nanmean(e_lin), atol=0.005)
    assert np.nanmean(np.nanvar(e_cnt, axis=0)) < 0.85 * np.nanmean(np.nanvar(e_lin, axis=0))
    assert np.all(np.isfinite(cnt["ERR"].data) == np.isfinite(lin["ERR"].data))


@pytest.mark.parametrize("gain", [0.125, (0.09, 0.125)])
def test_measured_gain(tmp_path, gain):
    """Rounding needs the true spacing of the electron peaks (the default gain is 0.105)."""
    ratio = {}
    for name, kwargs in (("default", {}), ("measured", {"gain": gain})):
        flux = []
        for rate in (RATE, 20):
            path = tmp_path / f"{name}_{rate}"
            path.mkdir()
            sci, back = _simulate(path, "slow", 0.2, 0.125, rate=rate)
            hdul = calibrate_file(sci, back_filename=back, photon_count=True, force=True, **kwargs)
            flux.append(np.nanmean(hdul[0].data) * hdul[0].header["EXPTIME"])
        ratio[name] = (flux[0] / flux[1]) / (RATE / 20)
    hdr = hdul[0].header
    assert hdr["GAIN"] == hdr["EFFGAIN"] == 0.125
    assert np.isclose(hdr["NOISE"], 0.2, rtol=0.1)
    assert np.allclose(flux, (RATE, 20), rtol=0.03)
    # with the wrong spacing, faint sources are too bright relative to bright ones
    assert np.isclose(ratio["measured"], 1, rtol=0.03)
    assert ratio["default"] > 1.05


def test_gain_keeps_values_in_adu():
    hdr = _header()
    hdr["PRD-MIN1"] = 0
    hdr = fix_header(hdr)
    keys = ("EFFGAIN", "RN", "FULLWELL")
    before = [hdr[key] / hdr["GAIN"] for key in keys]
    hdr = set_gain(hdr, 0.125)
    assert np.allclose([hdr[key] / hdr["GAIN"] for key in keys], before)


def test_calibrate_fast_is_left_alone(tmp_path):
    sci, back = _simulate(tmp_path, "fast", 0.4, 0.103)
    lin = calibrate_file(sci, back_filename=back, force=True)
    cnt = calibrate_file(sci, back_filename=back, force=True, photon_count=True)
    assert cnt[0].header["PHOTFRAC"] == 0
    assert np.allclose(lin[0].data, cnt[0].data, equal_nan=True, atol=1e-4)


def test_flat_keeps_errors_of_zero_pixels(tmp_path):
    sci, back = _simulate(tmp_path, "slow", 0.22, 0.105)
    shape = fits.getdata(back).shape
    flat = np.random.default_rng(SEED).normal(1, 0.02, shape).astype("f4")
    fits.HDUList(
        [
            fits.PrimaryHDU(flat, header=_header()),
            fits.ImageHDU(np.full(shape, 0.01, dtype="f4"), name="ERR"),
        ]
    ).writeto(tmp_path / "flat.fits")
    cnt = calibrate_file(sci, back_filename=back, photon_count=True, force=True)
    out = calibrate_file(
        sci, back_filename=back, flat_filename=tmp_path / "flat.fits", photon_count=True, force=True
    )
    good = np.isfinite(cnt["ERR"].data)
    assert np.all(np.isfinite(out["ERR"].data) == good)
    # cam2 before the NBS is not flipped
    expected = np.hypot(cnt["ERR"].data, cnt[0].data / flat * 0.01) / flat
    assert np.allclose(out["ERR"].data[good], expected[good], rtol=1e-4)


def test_emccd_raises(tmp_path):
    hdr = _header()
    del hdr["U_DETMOD"]
    hdr["U_EMGAIN"] = 300
    fits.writeto(tmp_path / "em.fits", np.full((2, 8, 8), 200, "uint16"), header=hdr)
    with pytest.raises(ValueError, match="EMCCD"):
        calibrate_file(tmp_path / "em.fits", photon_count=True)


def test_missing_background_raises(tmp_path):
    fits.writeto(tmp_path / "sci.fits", np.full((2, 8, 8), 200, "uint16"), header=_header())
    with pytest.raises(ValueError, match="background file"):
        calibrate_file(tmp_path / "sci.fits", photon_count=True)


def test_config_rejects_median():
    base = {"dpp_version": dpp.__version__, "calibrate": {"photon_count": True}}
    with pytest.raises(ValueError, match="photon counting"):
        PipelineConfig(**base, coadd={"coadd": True, "method": "median"})
    PipelineConfig(**base, coadd={"coadd": True, "method": "mean"})


def test_config_gain():
    base = {"dpp_version": dpp.__version__}
    for gain in (0.12, [0.12, 0.13], "data", "header"):
        config = PipelineConfig(**base, calibrate={"gain": gain})
        restored = PipelineConfig.model_validate(tomli.loads(config.to_toml()))
        assert restored.calibrate.gain == config.calibrate.gain
    for gain in (0, [0.12], [0.12, -0.13], "auto"):
        with pytest.raises(ValueError):
            PipelineConfig(**base, calibrate={"gain": gain})
    with pytest.raises(ValueError, match="zero points"):
        PipelineConfig(**base, calibrate={"gain": 0.12}, specphot={"unit": "Jy"})


@pytest.mark.parametrize(
    ("modes", "num_fast"), [(["slow", "slow"], 0), (["Fast", "slow"], 1), (["FAST", "fast"], 2)]
)
def test_fast_readout_warns_once(modes, num_fast):
    messages = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        assert warn_fast_readout(pd.DataFrame({"U_DETMOD": modes})) == num_fast
    finally:
        logger.remove(sink)
    assert len(messages) == (num_fast > 0)


def test_fast_readout_ignores_emccd():
    assert warn_fast_readout(pd.DataFrame({"U_EMGAIN": [300]})) == 0
