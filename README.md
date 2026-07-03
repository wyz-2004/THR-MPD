<div align="center">

# THR-MPD

**Target-Heterogeneous Validation-Risk-Gated Maturity Prediction for Composting Data**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

THR-MPD predicts compost maturity targets GI and C/N under structured
missingness and domain shifts. It uses target-specific branch pools,
**RG-DTA** dynamic attention, validation-risk gating, and safety fallback.
All routing decisions are fixed using inner validation before test evaluation.

<p align="center">
  <img src="assets/thr_mpd_framework.jpg" width="100%" alt="THR-MPD framework">
</p>

## Installation

Python 3.12 and an NVIDIA GPU are recommended.

```bash
git clone <repository-url>
cd THR-MPD

python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Running

Run the complete paper experiment with 10 grouped seeds and six leave-out
tests:

```bash
python train.py
```

Run a quick grouped test with one seed:

```bash
python train.py --seeds 2026 --skip-ood
```

Custom paths and seeds:

```bash
python train.py \
  --config configs/thr_mpd.toml \
  --data data/metadata_augmented.xlsx \
  --output runs/custom \
  --seeds 2026 2027
```

CPU smoke test:

```bash
python train.py --seeds 2026 --skip-ood --allow-cpu
```

Extended OOD stress diagnostics for supplementary analysis:

```bash
python train.py --extended-ood --output runs/extended_ood
```

Results are saved to `runs/train/` by default.

## Main Results

Mean MAE +/- standard deviation over 10 `StaticConfig_ID` grouped seeds:

| Model | GI MAE | C/N MAE |
|:--|--:|--:|
| HGB+mask | 18.668 +/- 3.460 | 2.368 +/- 0.542 |
| Target-specific consensus | 17.140 +/- 3.838 | 2.187 +/- 0.350 |
| **THR-MPD** | **17.062 +/- 3.689** | **2.088 +/- 0.405** |

<p align="center">
  <img src="assets/grouped_results.png" width="92%" alt="Grouped results">
</p>

## Outputs

| File | Content |
|:--|:--|
| `grouped_summary.csv` | Aggregated grouped metrics |
| `grouped_runs.csv` | Seed-level metrics and routing decisions |
| `grouped_predictions.csv` | Held-out predictions |
| `rg_dta_attention.csv` | RG-DTA attention statistics |
| `route_audit_summary.csv` | Dynamic routing vs. static consensus audit |
| `route_audit_by_seed.csv` | Seed-level route audit and safety decisions |
| `attention_variability_summary.csv` | Branch-weight variability across targets |
| `ood_results.csv` | Leave-out and safety-fallback results |
| `run_manifest.json` | Configuration and device information |

## Project Structure

```text
THR-MPD/
|-- assets/                 # Paper figures used in this README
|-- configs/thr_mpd.toml    # Paper configuration
|-- data/metadata_augmented.xlsx
|-- thr_mpd/
|   |-- data.py
|   |-- model.py
|   |-- rg_dta.py
|   `-- engine.py
|-- train.py                # Main entry point
|-- requirements.txt
`-- LICENSE
```

The dataset contains 3,947 observations. Every main split uses
`StaticConfig_ID` to prevent configuration-level leakage.

## License

Released under the [MIT License](LICENSE).

