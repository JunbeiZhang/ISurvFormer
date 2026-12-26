# ISurvFormer

ISurvFormer predicts survival risk from irregular longitudinal observations. It aligns visits on a time grid, uses a separate LSTM for each feature to impute missing values from the other features, and feeds the completed sequence into a causal Transformer.

## Quick start

Use Python 3.11 and run these commands from the repository root. The example runs on CPU.

```bash
python -m pip install -r requirements.txt
python main.py
```

The default run trains for up to 10 epochs. For a one-epoch check, use `python main.py --epochs 1`. Each run overwrites the previous results in `outputs/`.

## Example data

`synthetic.csv` contains simulated visits for 200 subjects. Each row represents one visit.

| Column | Meaning |
| --- | --- |
| `id` | Subject identifier |
| `times` | Visit time measured from baseline |
| `X1`, `X2`, `X3` | Time-invariant covariates |
| `y` | Longitudinal measurement, blank when missing |
| `tte` | Time from baseline to event or censoring |
| `label` | 1 for an event, 0 for censoring |

## Training and evaluation

1. `main.py` reserves 20% of subjects and uses the first of ten stratified folds on the remaining 80%. It holds out 20% of that fold's training subjects for validation. All splits are stratified by event status.
2. `data_load.py` builds a history for each subject still under follow-up at times 0, 1 and 2. It uses visits up to each prediction time, a grid spacing of 0.25 and a forecast horizon of 3 time units. Scaling statistics come from the training set.
3. `model.py` and `training_tools.py` train one model across all three prediction times. The loss combines Cox partial likelihood, time-to-event regression and reconstruction of randomly masked measurements.
4. The epoch with the highest mean validation C-index supplies the weights for test evaluation. `metrics.py` estimates the Breslow baseline hazard from the training set and computes test survival probabilities and metrics.

## Results

| File in `outputs/` | Contents |
| --- | --- |
| `metrics.csv` | Test C-index, integrated Brier scores, Uno's C and integrated AUC by prediction time |
| `predictions.csv` | Per-subject log risk, predicted remaining time and survival probability at the horizon |
| `survival_*.npz` | Subject IDs, time grid and survival curves for each prediction time |
| `history.csv` | Training loss and validation C-index by epoch |
| `model.pt`, `scaling.json` | Selected model weights and training-set means and standard deviations |

This example uses the fixed ISurvFormer configuration from the SMMR R1 experiments, with two Transformer layers, four attention heads, embedding dimension 64 and dropout 0.1. Adam uses a learning rate of 0.001 and weight decay of 0.00001. The example runs one fold on synthetic data and defaults to 10 epochs. The paper reports ten folds with up to 200 epochs per fold.
