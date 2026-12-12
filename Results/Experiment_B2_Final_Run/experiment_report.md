# Experiment B2 report

B2 uses the causal ERCOT dataset, feature order, chronological split, train-only scaler, architectures, optimizer, learning rates, batch size, epoch cap, early stopping, and seed documented in the notebook.
The custom serializable MAPE loss converts normalized targets and predictions to ERCOT MW using the training-fitted scaler before calculating percentage error.
Formula: y_MW = y_normalized * data_range_ERCOT + data_min_ERCOT; loss = 100 * mean(abs(y_true_MW-y_pred_MW) / max(abs(y_true_MW), epsilon)).
The compiled MAPE training and validation metric also operates in MW. B2 is not a literal reproduction of the original paper.

Split sizes: train=49075, validation=6134, test=6135; look-back=24.
Target dates: {'train_targets': ['2018-01-02 01:00:00', '2023-08-08 19:00:00'], 'validation_targets': ['2023-08-08 20:00:00', '2024-04-20 09:00:00'], 'test_targets': ['2024-04-20 10:00:00', '2025-01-01 00:00:00']}.

## B2 results

| Model | Best epoch | Epochs | Time (s) | MAE | RMSE | MAPE | sMAPE | R2 | PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM Model | 8 | 18 | 53.35 | 5709.1314 | 7149.5838 | 9.2941% | 9.9199% | 0.5500 | 21.5231 dB |
| CNN-LSTM Model | 10 | 20 | 83.39 | 1585.4732 | 2331.3830 | 2.5691% | 2.6239% | 0.9522 | 31.2564 dB |
| Attention-based LSTM Model | 34 | 44 | 631.14 | 927.8023 | 1323.3060 | 1.5364% | 1.5508% | 0.9846 | 36.1755 dB |
| Attention-based CNN-LSTM Model (Proposed Hybrid Model) | 42 | 52 | 322.55 | 770.1638 | 1116.9074 | 1.2953% | 1.2884% | 0.9890 | 37.6483 dB |

The results table compares the four B2 models. This standalone notebook does not load or overwrite other experiments. There is no exact reproduction claim.
