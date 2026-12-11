# Experiment B1 results

B1 changes only the training loss (MAPE) and learning rate (0.001 for all four models).
It retains A's causal data, ordered features, chronological split, train-only scaler, architectures, batch size, epoch cap, patience, and seed.
This is a leakage-safe paper-aligned comparison, not a literal reproduction of the original paper.

Data split sizes: train=49075, validation=6134, test=6135; look-back=24.
Target date ranges: {'train_targets': ['2018-01-02 01:00:00', '2023-08-08 19:00:00'], 'validation_targets': ['2023-08-08 20:00:00', '2024-04-20 09:00:00'], 'test_targets': ['2024-04-20 10:00:00', '2025-01-01 00:00:00']}.

## B1 results

| Model | Best epoch | Epochs run | Time (s) | MAE | RMSE | MAPE | sMAPE | R2 | PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM Model | 4 | 14 | 37.53 | 15026.7682 | 18162.5571 | 24.7853% | 29.5163% | -1.9039 | 13.4251 dB |
| CNN-LSTM Model | 8 | 18 | 68.22 | 4821.8399 | 6054.0900 | 8.5820% | 9.0321% | 0.6774 | 22.9677 dB |
| Attention-based LSTM Model | 1 | 11 | 156.55 | 7351.8417 | 9710.4511 | 11.8890% | 12.9668% | 0.1699 | 18.8639 dB |
| Attention-based CNN-LSTM Model (Proposed Hybrid Model) | 18 | 28 | 152.69 | 11772.4427 | 15376.1480 | 19.0215% | 21.9783% | -1.0813 | 14.8717 dB |

## Difference from A

Positive Improvement_* values mean improvement; negative values mean regression. See `comparison_A_vs_B1.csv` for all deltas.
