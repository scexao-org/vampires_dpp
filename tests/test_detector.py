import numpy as np
import pytest
from astropy.io import fits
from click.testing import CliRunner

from vampires_dpp.calib.calib_files import make_background_file
from vampires_dpp.calib.calibration import calibrate_file
from vampires_dpp.calib.detector import detector_summary
from vampires_dpp.cli.main import main
from vampires_dpp.organization import header_table

from .test_photon_counting import SEED, _header


def _simulate(path, gain, sigma, mode="slow", scale=1):
    """Raw files with signals of 0-20 e-/pix/frame and their background file"""
    rng = np.random.default_rng(SEED)
    shape = (20, 128, 128)
    bias = rng.normal(200, 3, shape[1:])
    signal = scale * np.geomspace(0.01, 20, shape[2])
    header = _header(mode)
    header["GAIN"] = 0.11
    paths = []
    for i in range(4):
        electrons = rng.poisson(signal, shape) + rng.normal(0, sigma, shape)
        paths.append(path / f"sci_{i}.fits")
        fits.writeto(paths[-1], np.rint(bias + electrons / gain).astype("uint16"), header=header)
    back = np.rint(bias + rng.normal(0, sigma / gain, (100, *shape[1:]))).astype("uint16")
    (path / "cals").mkdir()
    fits.writeto(path / "back.fits", back, header=header)
    make_background_file(path / "back.fits", output_directory=path / "cals")
    return paths, header_table(path.glob("cals/*.fits"), num_proc=1, quiet=True)


@pytest.mark.parametrize(
    ("gain", "sigma", "mode"),
    [(0.08, 0.2, "slow"), (0.125, 0.2, "slow"), (0.125, 0.25, "slow"), (0.09, 0.4, "fast")],
)
def test_measures_gain_from_data(tmp_path, gain, sigma, mode):
    summary = detector_summary(*_simulate(tmp_path, gain, sigma, mode))
    assert np.isclose(summary["gain"], gain, rtol=0.01)
    assert summary["gain_err"] < 0.01 * gain
    assert summary["header_gain"] == 0.11
    assert summary["default_gain"] == {"slow": 0.105, "fast": 0.103}[mode]
    assert np.isclose(summary["read_noise"] * gain, sigma, rtol=0.05)
    assert (summary["frac_rounded"] > 0.9) == (mode == "slow")
    assert np.isclose(np.nanmax(summary["signal"]) * gain, 20, rtol=0.2)
    assert (summary["num_files"], summary["num_frames"]) == (4, 20)


@pytest.mark.parametrize(("sigma", "scale"), [(0.9, 1), (0.2, 0.01)])
def test_gain_is_nan_if_peaks_are_not_resolved(tmp_path, sigma, scale):
    summary = detector_summary(*_simulate(tmp_path, 0.105, sigma, scale=scale))
    assert np.isnan(summary["gain"])


def test_gain_from_header(tmp_path):
    paths, table = _simulate(tmp_path, 0.125, 0.2)
    hdul = calibrate_file(paths[0], back_filename=table["path"][0], gain="header", force=True)
    assert hdul[0].header["GAIN"] == 0.11


def test_cli(tmp_path):
    paths, _ = _simulate(tmp_path, 0.125, 0.2)
    args = ["detector", "-c", str(tmp_path / "cals"), *map(str, paths)]
    result = CliRunner().invoke(main, args, catch_exceptions=False)
    assert result.exit_code == 0
    assert "camera 2, slow mode" in result.output
    assert "electron peaks: 0.12" in result.output
