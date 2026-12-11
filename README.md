# ERCOT Electricity Load Forecasting

Hourly ERCOT load forecasting with weather and calendar features. The project includes the paper's four model families—LSTM, CNN-LSTM, Attention LSTM, and the proposed Attention CNN-LSTM—and three documented experiment configurations.

The accompanying research paper is in [`Paper/`](Paper/).

## Dataset and preprocessing

The source data combines ERCOT hourly native-load records with hourly weather observations from the BKS, JDD, and TME ASOS stations. The current A/B1/B2 training notebooks use [`Data/Final_dataset_ERCOT_causal.csv`](Data/Final_dataset_ERCOT_causal.csv), containing 61,368 hourly rows and these ordered features:

`ERCOT`, `tmpc`, `relh`, `sped`, `feel`, `p01m`, `Max-T`, `Min-T`, `M-label`, `W-label`, `H-label`.

`Max-T` and `Min-T` are trailing 24-hour extrema, including the current hour. The notebooks use a chronological 80/10/10 split, `LOOK_BACK=24`, and fit the MinMaxScaler on training rows only (including the initial look-back history). The legacy `Data/Final_dataset_ERCOT_v2.csv` is retained as a project artifact; A/B1/B2 use the causal dataset above.

## Experiments

- **A — baseline:** MSE training loss; causal dataset and train-only scaler.
- **B1 — MAPE on normalized targets:** retained for comparison and diagnosis. MinMax normalization maps the minimum training load to zero, making this loss ill-conditioned for MAPE. See [`Experiment_B1/experiment_report.md`](Experiment_B1/experiment_report.md).
- **B2 — MAPE in MW:** same setup as B1, with a serializable custom loss that converts normalized targets and predictions back to MW before computing MAPE. See [`Experiment_B2/experiment_report.md`](Experiment_B2/experiment_report.md).

The experiment runs are not exact reproductions of the paper's preprocessing and evaluation protocol. B1 is included as a diagnostic result, not as the recommended MAPE implementation.

### Proposed Attention CNN-LSTM test results

| Run | MAE (MW) | RMSE (MW) | MAPE (%) | sMAPE (%) | R² | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| A | 1,299.06 | 1,824.34 | 2.2601 | 2.2220 | 0.9707 | 33.3866 |
| B1 | 11,772.44 | 15,376.15 | 19.0215 | 21.9783 | -1.0813 | 14.8717 |
| B2 | **770.16** | **1,116.91** | **1.2953** | **1.2884** | **0.9890** | **37.6483** |

Full four-model metrics and comparisons are in `test_performance_table.csv`, [`Experiment_B1/results.csv`](Experiment_B1/results.csv), [`Experiment_B2/results.csv`](Experiment_B2/results.csv), and [`Experiment_B2/comparison_A_B1_B2.csv`](Experiment_B2/comparison_A_B1_B2.csv).

## Setup

The training notebooks were run locally with Python 3.12.16 and TensorFlow 2.22.0. GPU training requires a supported NVIDIA driver and a TensorFlow environment that can access the GPU; the notebooks stop if the GPU preflight fails.

From the repository root on Ubuntu:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install tensorflow==2.22.0 numpy pandas matplotlib scikit-learn holidays joblib jupyterlab ipykernel
python -m ipykernel install --user --name ercot-tf --display-name "Python (ERCOT TF)"
jupyter lab
```

Open a notebook from the JupyterLab file browser and select the **Python (ERCOT TF)** kernel. Start JupyterLab from the repository root so the relative `Data/` paths resolve. To run a specific experiment, open one of:

- `Notebook/updated_EROCT.ipynb` — A
- `Notebook/experiment_B1.ipynb` — B1
- `Notebook/experiment_B2.ipynb` — B2

Each notebook saves its results to its existing experiment-specific locations. B1 and B2 do not overwrite A's model or scaler artifacts.

`requirements.txt` describes the FastAPI application environment and does not install the full notebook/GPU stack above.

## Repository contents

- `Data/` — ERCOT, ASOS, and processed datasets.
- `Data cleaning/`, `Data Preprocessing/`, `Correlation Analysis/` — source data preparation and analysis notebooks.
- `Notebook/` — model training notebooks; local backup copies are excluded from publication.
- `Experiment_B1/`, `Experiment_B2/` — independent models, scalers, histories, predictions, plots, configuration, and reports.
- `Paper/` — accompanying paper.

## Citation and license

Please cite the paper included in `Paper/` when using its methods. This repository currently has no `LICENSE` file, so reuse terms are not declared.
