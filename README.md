# THR-MPD

GI and C/N regression with target-specific predictors, risk-guided aggregation,
and input-support screening.

## Setup

Python 3.12 is required. Install a PyTorch build suitable for your device, then:

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

The default run trains both targets for seeds 2026-2035 using configuration-group
splits, an epoch cap of 140 and batch size 96. CUDA is enabled by default.

```bash
python train.py --seeds 2026 --allow-cpu
python train.py --data data/metadata_augmented.xlsx --output runs/custom
```

Run `python train.py --help` for available options. Optional TOML settings can be
passed with `--config`; no configuration file is needed for the default run.

## Data

The included workbook uses the `ML_All_Std` sheet. `StaticConfig_ID` identifies
configuration groups. Targets are `GI` and `C_N`; `Compost_time_day` is elapsed
time. Missingness columns use the `miss_` prefix: 1 means missing, 0 observed.

## Structure

```text
THR-MPD/
|-- train.py
|-- LICENSE
|-- README.md
|-- requirements.txt
|-- data/
|   `-- metadata_augmented.xlsx
`-- thr_mpd/
    |-- __init__.py
    |-- data.py
    |-- model.py
    |-- rg_dta.py
    |-- support.py
    `-- engine.py
```

Outputs are written to `runs/train/`: per-seed and aggregate metrics, predictions,
fusion weights, screening decisions and runtime settings.

## License

Code is released under the [MIT License](LICENSE). Third-party data and
dependencies remain subject to their respective terms.
