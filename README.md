# QuakeLiq

Author: Shihao Xiao<br>
Contact: sxiaoai@connect.ust.hk<br>
Date: August 2026

QuakeLiq is an open-source tool for near-real-time regional assessment of earthquake-induced surface liquefaction manifestations.

## Workflow

1. Search the USGS catalog and select a target earthquake.
2. Download PGA and PGV for the selected event.
3. Define the prediction domain from PGA.
4. Prepare PGV, LPI, groundwater-table depth (GWTD), distance to persistent water (Dist2Water), and land cover.
5. Run the five-predictor `brms` model. 
6. Write predictor maps, posterior summaries, and a quicklook figure.

| Predictor | Unit | Source resolution | Processing |
| --- | --- | --- | --- |
| PGV | cm/s | ~1 km | USGS ShakeMap |
| LPI | dimensionless | ~90 m | Liquefaction potential index; Calculated from event PGA and magnitude |
| GWTD | m | ~1 km | Groundwater-table depth; truncated at -20 m |
| Dist2Water | km | ~30 m | Distance to persistent surface water; truncated at 10 km for the model |
| Land cover | categorical | ~100 m | Urban, cropland, vegetated, or other |

## Project structure

```text
QuakeLiq/
|-- .gitattributes                         # Git LFS rule for the fitted model
|-- .gitignore                             # Runtime and local-file exclusions
|-- README.md                              # Project overview, setup and usage
|-- QuakeLiq.ipynb                         # Interactive notebook entry point
|-- Input.txt                              # Dataset paths and runtime settings
|-- requirements.txt                       # Python dependencies
|-- LICENSE                                # Software license
|-- src/
|   |-- __init__.py                        # Public Python interface
|   |-- QuakeLiq_main.py                   # End-to-end workflow orchestration
|   |-- define_file_path.py                # Configuration parsing and validation
|   |-- search_earthquake_events.py        # USGS earthquake search
|   |-- download_PGA_PGV.py                # ShakeMap selection and preparation
|   |-- create_liquefaction_affected_area.py # PGA-based prediction domain
|   |-- feature_extraction.py              # Five-predictor preparation
|   |-- model_prediction.py                # R/brms execution and raster outputs
|   `-- plot_utils.py                      # Quicklook generation
|-- r/
|   |-- setup_packages.R                   # R package installation
|   `-- predict_brms.R                     # Posterior prediction with brms
|-- model/
|   |-- quakeliq_hbm_20260707.rds          # Pre-fitted HBM
|   |-- README.md                          # Model documentation
|   `-- LICENSE                            # Model license
|-- tests/                                 # Python and model-integrity tests
|-- data/
|   |-- README.md                          # Data sources and expected paths
|   |-- reference_grid/                    # Global 250 m reference grid
|   |-- lpi/                               # Regional LPI coefficient rasters
|   |-- groundwater_table_depth/           # Regional GWTD rasters
|   |-- landcover/                         # Global land-cover raster
|   `-- seasonality/                       # Cached surface-water tiles
`-- results/                               # Created at runtime; event outputs
    `-- <run_id>/                           # One single- or composite-event run
```

The large third-party rasters under `data/` are not distributed with QuakeLiq; see `data/README.md` for their sources and expected paths. They may also be stored elsewhere and referenced with absolute paths in `Input.txt`. The `results/` directory contains runtime outputs and is not part of the source distribution.

## Installation and data

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

Install R 4.2 or newer. If `Rscript` is not on `PATH`, enter its absolute path under `RscriptExe` in `Input.txt`. The notebook can install the required R packages in the project-local `.r-library`.

Download the external rasters listed in [data/README.md](data/README.md). Their required paths are already given in `Input.txt`. The final model is included at `model/quakeliq_hbm_20260707.rds`.

## Settings and run

Edit `Input.txt` before a run. The default settings are:

- `DomainMode = threshold`
- `PGAThreshold = 0.1` g
- `N_DRAWS = 200`

`threshold` predicts only cells with PGA at or above the configured threshold. `rectangle` predicts all valid reference-grid cells inside the bounding rectangle of that threshold area.

Start Jupyter in the project directory, open `QuakeLiq.ipynb`, set the USGS event ID, and run all cells.

For a single earthquake:

```python
event_id = "us7000pn9s"

result = run_quakeliq(
    event_id=event_id,
)
```

For an earthquake sequence, provide at least two USGS event IDs. This mode represents the cumulative influence of multiple earthquakes. The component events are processed as follows:

1. **PGV:** Select the maximum PGV across all component events at each pixel.
2. **PGA:** Use the pixel-wise maximum PGA to define the union of the potentially affected areas.
3. **LPI:** Calculate LPI separately for each event using its PGA and magnitude, then select the maximum component LPI at each pixel.
4. **Primary event:** Select the event with the largest magnitude; if magnitudes are equal, select the event with the earliest origin time.

```python
composite_event_ids = ["us6000jllz", "us6000jlqa"]

result = run_quakeliq(
    composite_event_ids=composite_event_ids,
)
```

Display the quicklook and output directory after either run:

```python
from IPython.display import Image, display

display(Image(filename=str(result.quicklook)))
print("Results:", result.output_dir)
```

## Runtime benchmark

On a desktop computer with an Intel Core i7-11700 CPU (2.50 GHz) and 32 GB RAM, the complete assessment of the 2025 Mw 7.7 Mandalay, Myanmar earthquake (`us7000pn9s`) took approximately 4 min. For most earthquakes smaller than Mw 8, QuakeLiq typically completes the assessment within 10 min.

## Outputs

Each run is written to `results/<run_id>/`:

- `ShakeMap/`: PGA and PGV inputs.
- `feature_maps/`: five predictor rasters and the prediction-domain mask.
- `prediction_input.parquet` and `prediction_quantiles.parquet`.
- `assessment_results/`: posterior probability rasters and quicklook figure.
- `run_metadata.json`, `posterior_draw_metadata.csv`, and `run.log`.

The result is the probability that a ~250 m cell contains at least one mapped surface liquefaction manifestation. It does not estimate subsurface liquefaction.

## License

This project is licensed under the terms provided in the `LICENSE` file. The fitted model and third-party datasets may be subject to their own licenses; see `model/LICENSE` and `data/README.md` for details.

## Contact

For questions, suggestions or collaboration, contact Shihao Xiao at sxiaoai@connect.ust.hk.
