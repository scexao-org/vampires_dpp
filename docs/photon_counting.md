(photon-counting)=
# Photon counting and linearity correction

These tools are for qCMOS data with few photoelectrons per pixel and frame. They can be used in the pipeline or from Python, and they are off by default.

**This is best-effort code.** `vampires_dpp` does not come with a measured detector response yet, and the [configuration reference](configuration.md) lists what is still to do. Check the fluxes in your data (e.g., with injected sources) before you publish them.

## Look at your data

Create the background files from darks as usual, and run `dpp detector` on the raw files.

```
dpp calib -o master_cals back darks/**/*.fits
dpp detector -c master_cals raw/*.fits
```

For each camera, readout mode, and exposure time, this prints

- the gain from the spacing of the electron peaks, next to the values in the header and in the pipeline
- the read noise, and in how many pixels photon counting lowers the noise (this needs a read noise below about 0.29 e-, which in practice means "slow" mode)
- the signal in e-/pix/frame, which is the range that the response curve should cover

## In the pipeline

Add the options to your configuration file. Each of them is optional and can be used without the others.

```toml
[calibrate]
calib_directory = "master_cals"
gain = "data"
photon_count = true
linearity_file = "linearity.csv"

[coadd]
method = "mean"
```

The [configuration reference](configuration.md) describes the options and the columns of the CSV file. If the data were already processed, add `--redo calibrate` to `dpp run`.

## In Python

`header_table` uses multiprocessing, so put the code inside `if __name__ == "__main__":` if you run it as a script instead of in a notebook.

### Measure the gain

`detector_summary` needs raw files from one camera and readout mode.

```python
from pathlib import Path

from vampires_dpp.calib.detector import detector_summary
from vampires_dpp.organization import header_table

table = header_table(Path("raw").glob("*.fits"))
calib_table = header_table(Path("master_cals").glob("**/*.fits"))
paths = table.loc[table["U_CAMERA"] == 1, "path"]

summary = detector_summary(paths, calib_table)
gain = summary["gain"]  # e-/adu, NaN if the electron peaks are not resolved
```

### Calibrate a raw file

`calibrate_file` is the first step of the pipeline. It subtracts the background, masks saturated pixels, applies the options, and returns the frames in e-/s. Combine the frames with a mean, because a median loses the signal of faint sources.

```python
import numpy as np

from vampires_dpp.calib.calib_files import match_calib_file
from vampires_dpp.calib.calibration import calibrate_file

path = paths.iloc[0]
back_path = match_calib_file(path, calib_table)["backfile"]
hdul = calibrate_file(
    path,
    back_filename=back_path,
    gain=gain,
    photon_count=True,
    linearity_filename="linearity.csv",
    force=True,  # do not use an existing *_calib.fits file
)
cube = hdul[0].data * hdul[0].header["EXPTIME"]  # e-/pix/frame
image = np.nanmean(cube, axis=0)
```

### Use your own arrays

The steps are also separate functions. Round before the flat correction and before any interpolation, because both move the values away from whole electrons.

```python
from astropy.io import fits

from vampires_dpp.calib.linearity import (
    linearity_factor,
    load_linearity_curve,
    mean_signal_level,
)
from vampires_dpp.calib.photon_counting import round_photons
from vampires_dpp.util import load_fits

raw, header = load_fits(path, header=True)
with fits.open(back_path) as hdul:
    electrons = (raw - hdul[0].data) * gain
    read_noise = hdul["ERR"].data * gain

counted = electrons.copy()
read_variance, rounded = round_photons(counted, read_noise)  # in-place
image = np.mean(counted, axis=0)

curve = load_linearity_curve("linearity.csv", header)
level = mean_signal_level(image, read_variance, len(counted))
image *= linearity_factor(level, *curve)
```

### Check the gain

Photon counting should not change the mean signal. If the gain is wrong, it changes the flux of faint sources, while bright sources stay the same.

```python
for low, high in ((0.1, 1), (1, 10), (10, 100)):
    pixels = (level > low) & (level < high)
    ratio = np.nansum(counted[:, pixels]) / np.nansum(electrons[:, pixels])
    print(f"{low}-{high} e-/pix/frame: {ratio:.3f}")
```

The ratio should be close to 1 in all rows. Files with few frames have few counts at low signal, so use the sums of several files.

### Write a response curve

`vampires_dpp` does not measure the curve. If you have one, e.g., from a flat lamp at different signal levels, save it with

```python
import pandas as pd

# signal: measured e-/pix/frame with the same gain
# factor: true signal / measured signal
curves = {1: (signal_1, factor_1), 2: (signal_2, factor_2)}
tables = [
    pd.DataFrame(
        {
            "camera": camera,
            "readmode": "slow",
            "signal": signal,
            "factor": factor,
        }
    )
    for camera, (signal, factor) in curves.items()
]
pd.concat(tables).to_csv("linearity.csv", index=False)
```
