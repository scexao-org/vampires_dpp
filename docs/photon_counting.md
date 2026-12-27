(photon-counting)=
# Photon counting and linearity correction

These options are for qCMOS data with few photoelectrons per pixel and frame. They are off by default.

**This is best-effort code.** `vampires_dpp` does not come with a measured detector response yet, and the [configuration reference](configuration.md) lists what is still to do. Check the fluxes in your data (e.g., with injected sources) before you publish them.

## Overview

All corrections are part of the calibration step. `dpp run` applies them to each raw file, before the frames are aligned and combined. The steps marked with * are the ones described here.

```text
raw files                                   option in the configuration
    |
    v
calibration of each file
  * measure the gain (once per camera)      gain = "data"
    subtract the background                 calib_directory
  * round to whole photoelectrons           photon_count = true
  * correct the detector response           linearity_file = "linearity.csv"
    divide by the flat                      flat_correct = true
    |
    v
frame selection and alignment
    |
    v
coadd of the frames                         [coadd] method = "mean"
    |
    v
ADI cubes, difference images, Stokes images
    |
    v
your post-processing (e.g., PSF subtraction)
    |
    v
fluxes and contrasts
```

You have to set each option yourself. `photon_count = true` alone only rounds the data.

| Option | If you leave it out |
| --- | --- |
| `gain` | The default gain of the pipeline is used. With `photon_count`, a warning is logged. |
| `photon_count` | The data are not rounded. |
| `linearity_file` | The detector response is not corrected. The pipeline does not derive it from your data. |
| `[coadd] method` | The default is a median, which loses the signal of faint sources. With `photon_count`, the pipeline stops with an error. |

## Run the pipeline

First, create the background files from darks and look at the raw data.

```bash
dpp calib -o master_cals back darks/**/*.fits
dpp detector -c master_cals raw/*.fits
```

For each camera, readout mode, and exposure time, `dpp detector` prints

- the gain from the spacing of the electron peaks, next to the values in the header and in the pipeline
- the read noise, and in how many pixels photon counting lowers the noise (this needs a read noise below about 0.29 e-, which in practice means "slow" mode)
- the signal in e-/pix/frame, which is the range that the response curve should cover

Then add the options to your configuration file and use `dpp run` as usual. If the data were already processed, add `--redo calibrate`.

```toml
[calibrate]
calib_directory = "master_cals"
gain = "data"
photon_count = true
linearity_file = "linearity.csv"

[coadd]
method = "mean"
```

## The response curve

`linearity_file` is a table with the measured signal and the factor (true / measured signal) for each camera and readout mode. **Without this file, the response is not corrected.** Photon counting still works, a warning is logged, and `LINCORR` is false in the headers.

You have to make the curve before you run the pipeline. There are two ways

- Measure it with a flat lamp at different signal levels.
- If there is no lamp measurement, estimate it from on-sky data. For example, compare exposures of the same star with different exposure times, because the corrected count rates in e-/s should be the same. This is only an estimate, so include its uncertainty in the errors of your fluxes.

Save the curve with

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

## Fluxes after post-processing

Photon counting does not need a correction at the end, because it does not change the mean flux if the gain is right.

### If the pipeline used a response curve

The coadded frames, ADI cubes, and Stokes images are already corrected, so do not apply the factor again. The contrast of a source is its flux in the PSF-subtracted image, divided by the throughput of the PSF subtraction (e.g., from injected sources) and by the flux of the star in the same data.

### If you correct the response at the end

If the data were processed without `linearity_file`, the source and the star need different factors. A faint source only adds a small signal to the halo of the star, so its factor is the slope of the response curve at the level of the halo.

```python
import numpy as np
from astropy.io import fits

from vampires_dpp.calib.linearity import (
    faint_source_factor,
    linearity_factor,
    load_linearity_curve,
)

# coadded frame of one camera before the PSF subtraction
frame, header = fits.getdata(coadded_file, header=True)
level = np.squeeze(frame) * header["EXPTIME"]  # e-/s to e-/pix/frame
curve = load_linearity_curve("linearity.csv", header)

# halo at the position (y, x) of the source
source_factor = faint_source_factor(level[y, x], *curve)
star = level[star_aperture]
star_factor = np.sum(star * linearity_factor(star, *curve)) / np.sum(star)

contrast = source_flux / throughput / star_flux
contrast *= source_factor / star_factor
```

This works for sources that are fainter than the halo around them. Detection limits need the same factor. So does polarized light, with the total intensity as the halo. The curves of the two cameras are different, so do this for each camera.

### Fluxes in Jy

The built-in zero points were measured with the default gain, so they cannot be used together with `gain`. Multiply the contrast by the flux density of the star instead, or reduce a standard star with the same options.

## In Python

The steps can also be used without the pipeline. `header_table` uses multiprocessing, so put the code inside `if __name__ == "__main__":` if you run it as a script instead of in a notebook.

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

`calibrate_file` is the calibration step of the pipeline. It returns the frames in e-/s. Combine them with a mean.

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
    linearity_filename="linearity.csv",  # leave out for no correction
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
