# ERCOT Electricity Load Forecasting

Hourly ERCOT load forecasting with weather and calendar features. The project compares LSTM, CNN-LSTM, Attention LSTM, and Attention CNN-LSTM models across Experiments A, B1, and B2.

## Dataset

`Data/Final_dataset_ERCOT_causal.csv` is the published 61,368-row hourly dataset. The CSV contains a timestamp and the model inputs `ERCOT`, `tmpc`, `relh`, `sped`, `feel`, `p01m`, `Max-T`, `Min-T`, `M-label`, `W-label`, and `H-label`. The notebook selects these inputs in that order. `Max-T` and `Min-T` are causal trailing 24-hour extrema, including the current hour.

The experiments use a chronological 80/10/10 split, a 24-hour look-back, and a `MinMaxScaler` fit only on the training span, including the initial look-back history.

## Experiments and published results

- **A:** MSE training loss.
- **B1:** MAPE applied to normalized targets; retained as a diagnostic comparison.
- **B2:** A serializable custom MAPE loss that converts normalized load values back to MW before calculating percentage error.

The published runs use causal `Max-T` and `Min-T` features and are **not exact reproductions of the original paper**. The B2 notebook is self-contained: it does not load files or weights from A or B1. The comparison in `Results/comparison_A_B1_B2.csv` is a published result artifact and is not needed to run B2.

Proposed Attention CNN-LSTM test results:

| Run | MAE (MW) | RMSE (MW) | MAPE (%) | sMAPE (%) | R² | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| A | 1,299.06 | 1,824.34 | 2.2601 | 2.2220 | 0.9707 | 33.3866 |
| B1 | 11,772.44 | 15,376.15 | 19.0215 | 21.9783 | -1.0813 | 14.8717 |
| B2 | **770.16** | **1,116.91** | **1.2953** | **1.2884** | **0.9890** | **37.6483** |

`Results/results.csv` contains all four B2 models. The report and configuration are in `Results/`.

## Setup and run

The B2 environment used Python 3.12.16 and TensorFlow 2.22.0. The notebook requires TensorFlow to see a working GPU; it stops instead of falling back to CPU training.

From the project root on Ubuntu:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ercot-tf --display-name "Python (ERCOT TF)"
export PYTHONHASHSEED=42
export TF_DETERMINISTIC_OPS=1
jupyter lab
```

Open `Notebook/experiment_B2.ipynb` with the **Python (ERCOT TF)** kernel and run cells in order. The notebook finds the project root from either the project root or the `Notebook/` directory, then reads the published causal dataset.

New outputs are written to `Experiment_B2_Final_Run/`: four model files, the scaler, training histories, test predictions, results, configuration, and report. The notebook refuses to run if that directory already contains files, so prior outputs are not overwritten. This simplified notebook does not generate plots; the existing published plots remain under `Results/plots/`.

## License

No `LICENSE` file is included, so reuse terms are not declared.
