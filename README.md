# Presidente Prudente Weather Radar Dataset

**384 PNG images · 640 × 640 pixels · 72 acquisition dates · São Paulo, Brazil**

The Presidente Prudente (PP) dataset supports research on the super-resolution of rendered weather radar images. It contains the exact crops used in the accompanying study, with the original colors and transparency preserved. Fixed chronological splits allow researchers to compare training on PP with transfer from another radar.

[Download the images](PP-Radar-PNG.zip) · [Browse the manifest](manifest.csv) · [Verify and evaluate](evaluate.py) · [Cite the paper](#citation)

## Three examples from the test set

These are the three acquisitions shown in the paper. Select an image to open its original RGBA crop. The percentages indicate how much of each crop has positive opacity.

| 50th percentile · 1.67% | 75th percentile · 6.22% | 95th percentile · 28.53% |
|:---:|:---:|:---:|
| [![Sparse radar echoes, 9 January](examples/prudente_20260109_052341.648.png)](examples/prudente_20260109_052341.648.png) | [![Scattered radar echoes, 11 January](examples/prudente_20260111_170841.498.png)](examples/prudente_20260111_170841.498.png) | [![Widespread radar echoes, 1 January](examples/prudente_20260101_225341.219.png)](examples/prudente_20260101_225341.219.png) |
| 9 Jan 2026 · 05:23 | 11 Jan 2026 · 17:08 | 1 Jan 2026 · 22:53 |
| 6,856 visible pixels | 25,486 visible pixels | 116,850 visible pixels |

The examples are nearest to the 50th, 75th and 95th percentiles of visible coverage in the test set. The times follow the filenames. The source does not specify a time zone. Across all 192 test images, mean visible coverage is 5.53% and median coverage is 1.66%.

## Citation

**If you use this dataset in your research, please cite the accompanying paper.**

João Paulo Papa, João Renato Ribeiro Manesco, and Kelton Augusto Pontara da Costa. *Self-Supervised Weather Radar Image Super-Resolution via Dynamically Sparse Restricted Boltzmann Machines*. Manuscript, 2027.

[Download the BibTeX entry](citation.bib) · [View the citation metadata](CITATION.cff)

## Data and splits

The [image archive](PP-Radar-PNG.zip) contains three directories. The PNGs in [examples](examples) are exact copies from the test set and do not add observations.

| Directory | Selected dates, first to last | Dates | Images per date | Images |
|:---|:---|---:|---:|---:|
| `train/` | 3 Jan – 26 Aug 2025 | 32 | 4 | 128 |
| `val/` | 7 Sep – 28 Dec 2025 | 16 | 4 | 64 |
| `test/` | 1 Jan – 31 Jan 2026 | 24 | 8 | 192 |
| **Total** | | **72** | | **384** |

The source archive contains 29,087 distinct PNG files from 260 dates between January 2025 and January 2026, with gaps in the acquisition record. This release contains the study subset. No date occurs in more than one split.

The sampling windows were January through August 2025 for training, 2 September through 30 December 2025 for validation, and January 2026 for testing. Dates with too few frames were excluded. From an ordered list of `n` eligible dates, the selection takes `m` entries at zero-based indices `floor((j + 0.5) * n / m)` for `j = 0, …, m − 1`. The same rule selects frames within a date. Selection uses acquisition order alone.

## Radar and image formation

The S-band radar in Presidente Prudente operates at 2.8 GHz with 250 m radial resolution and 1° azimuthal resolution. It scans 12 elevations from 0.3° to 45° at intervals of approximately 7.5 minutes. The pseudo-constant altitude plan position indicator (PCAPPI) method combines the elevations to estimate reflectivity at a reference altitude of 3.5 km.

The original rendering uses a 1,024 × 1,024 Cartesian grid with a coverage radius of 240 km. Each released image is a central 640 × 640 crop, corresponding to rows and columns 192 through 831 in zero-based indexing. Cropping preserves the grid spacing. Each channel has 8 bits.

The files contain rendered colors and an alpha channel. The paper evaluates reconstruction of **image luminance**. The PNG values alone do not provide calibrated reflectivity in dBZ or rainfall rates.

## Reproduce the evaluation

The [SHA-256 checksums](SHA256SUMS) cover the image archive, manifest, and example PNGs.

Download or clone this repository. From its root, run the following commands with Python 3.10 or later. The verification reads the ZIP directly.

```bash
python -m pip install numpy Pillow
python evaluate.py --verify
python -m zipfile -e PP-Radar-PNG.zip ppdata
```

The [manifest](manifest.csv) records the split, filename, acquisition timestamp, crop bounds, number of visible pixels and SHA-256 digests for every image. The bounds use the half-open convention `[x0, x1) × [y0, y1)`. The digest `png_sha256` covers the distributed PNG bytes. The digests `rgba_sha256` and `luma_sha256` cover decoded pixel arrays in row-major order. The digest `source_png_sha256` identifies the original full-size PNG before cropping.

1. Save a mask marking all pixels whose original alpha is greater than zero. Composite the RGBA crop over black, convert to YCbCr and divide the 8-bit Y channel by 255.
2. For the 2× task, downsample the luminance to 320 × 320 using PyTorch bicubic interpolation with `antialias=True` and `align_corners=False`. Clip to [0, 1]. For the bicubic baseline, upsample to 640 × 640 with the same settings and clip again.
3. Save one reconstructed 640 × 640 luminance array per test image as a floating-point NumPy file in [0, 1]. Replace only the final `.png` suffix with `.npy`, retaining the milliseconds in each filename. Run the command below once per model and seed.

```bash
python evaluate.py --predictions path/to/predictions
```

The primary RMSE pools squared errors over the **4,347,300 visible test pixels** before taking the square root. The script also reports errors on transparent pixels and the full grid. The paper averages the resulting RMSEs across the three training seeds.
