"""Train and evaluate ISurvFormer on the bundled synthetic cohort."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_load import FEATURES, read_data
from model import DynamicSurvTransformer
from training_tools import evaluate, train_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    seed = 42
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    subjects, prefixes = read_data(root / "synthetic.csv")
    # Use the first evaluation fold of the SMMR R1 protocol.
    _, evaluation = train_test_split(
        subjects, test_size=0.8, stratify=subjects.event, random_state=seed
    )
    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    train_idx, test_idx = next(folds.split(evaluation, evaluation.event))
    train = evaluation.iloc[train_idx]
    test = evaluation.iloc[test_idx]
    fit, validation = train_test_split(
        train, test_size=0.2, stratify=train.event, random_state=seed + 1
    )

    torch.manual_seed(seed + 1)
    model = DynamicSurvTransformer(
        input_dim=len(FEATURES), d_model=64, num_layers=2, nhead=4, dropout=0.1
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    best_epoch, history, fitted = train_one(
        model, optimizer, prefixes, fit.index, validation.index, args.epochs
    )
    folder = root / "outputs"
    folder.mkdir(exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    evaluate(model, fitted, prefixes, test.index, folder)
    print(f"Best epoch: {best_epoch}")
    print(pd.read_csv(folder / "metrics.csv").to_string(index=False))
    print(f"Results saved to {folder}")


if __name__ == "__main__":
    main()
