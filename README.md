# ERCOT Electricity Load Forecasting

Hourly ERCOT load forecasting with weather and calendar features. The project compares LSTM, CNN-LSTM, Attention LSTM, and Attention CNN-LSTM models across Experiments A, B1, and B2.

## Dataset

The notebooks use [`Data/Final_dataset_ERCOT_causal.csv`](Data/Final_dataset_ERCOT_causal.csv), a 61,368-row hourly dataset combining ERCOT load with ASOS weather and calendar features. It contains the ordered inputs `ERCOT`, `tmpc`, `relh`, `sped`, `feel`, `p01m`, `Max-T`, `Min-T`, `M-label`, `W-label`, and `H-label`. `Max-T` and `Min-T` are trailing 24-hour extrema including the current hour.

Experiments use a chronological 80/10/10 split, a 24-hour look-back, and a MinMaxScaler fit on training rows only, including the initial look-back history.

## Experiments and results

- **A:** MSE training loss on the causal dataset.
- **B1:** MAPE on MinMax-normalized targets. The minimum training load maps to zero, making this MAPE loss ill-conditioned; B1 is retained as a diagnostic comparison.
- **B2:** Custom serializable MAPE loss that converts normalized targets and predictions back to MW before computing the percentage error.

The runs use the project’s causal preprocessing and are **not exact reproductions of the original paper**.

Proposed Attention CNN-LSTM test results:

| Run | MAE (MW) | RMSE (MW) | MAPE (%) | sMAPE (%) | R² | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| A | 1,299.06 | 1,824.34 | 2.2601 | 2.2220 | 0.9707 | 33.3866 |
| B1 | 11,772.44 | 15,376.15 | 19.0215 | 21.9783 | -1.0813 | 14.8717 |
| B2 | **770.16** | **1,116.91** | **1.2953** | **1.2884** | **0.9890** | **37.6483** |

[`Results/results.csv`](Results/results.csv) contains all four B2 models. [`Results/comparison_A_B1_B2.csv`](Results/comparison_A_B1_B2.csv) contains the cross-experiment comparison. The report and configuration are in `Results/`.

## Setup and notebook

The training environment used Python 3.12.16 and TensorFlow 2.22.0. GPU training requires a supported NVIDIA driver and GPU-enabled TensorFlow.

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ercot-tf --display-name "Python (ERCOT TF)"
jupyter lab
```

Open `Notebook/experiment_B2.ipynb` with the **Python (ERCOT TF)** kernel. Start JupyterLab from the repository root; the notebook reads `Data/Final_dataset_ERCOT_causal.csv` using that relative path.

**Run prerequisite:** the B2 notebook also reads `Experiment_B1/experiment_config.json` and `Experiment_B1/scaler.pkl` during preflight, and `Experiment_B1/results.csv` for its final comparison. Those B1 artifacts are excluded from this minimal publication structure. The dataset path resolves as documented, but the full notebook run will stop at the B1-dependent preflight unless these files are supplied or the notebook is updated.

## License

No `LICENSE` file is included, so reuse terms are not declared.
