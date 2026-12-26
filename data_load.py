from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch


LANDMARKS = (0.0, 1.0, 2.0)
HORIZON = 3.0
STEP = 0.25
FEATURES = ["X1", "X2", "X3", "y"]


def read_data(path):
    rows = pd.read_csv(path, dtype={"id": str}).sort_values(["id", "times"], kind="stable")
    if rows[["id", "times", "label", "tte"]].isna().any().any() or (rows.times < 0).any():
        raise ValueError("Invalid subject ID, time or event indicator")
    if rows.groupby("id")[["label", "tte"]].nunique().gt(1).any().any():
        raise ValueError("Inconsistent outcomes within a subject")
    if not rows.label.isin([0, 1]).all():
        raise ValueError("Expected a binary event indicator")
    rows["event"] = rows.label.eq(1)
    rows = rows[rows.times < rows.tte]
    subjects = rows.drop_duplicates("id").set_index("id")
    return subjects, [load_data(rows, subjects, s) for s in LANDMARKS]


@dataclass
class Prefix:
    ids: np.ndarray
    values: torch.Tensor
    times: torch.Tensor
    valid: torch.Tensor
    duration: torch.Tensor  # residual from landmark, in original units
    event: torch.Tensor
    landmark: float
    horizon: float
    scale: float
    dynamic: torch.Tensor

    def __len__(self):
        return len(self.ids)

    @property
    def grid(self):
        return np.linspace(0, self.horizon, 101)

    def subset(self, ids):
        keep = np.isin(self.ids, ids)
        return replace(
            self,
            **{
                k: getattr(self, k)[keep]
                for k in ("ids", "values", "times", "valid", "duration", "event")
            }
        )


def load_data(f, subjects, landmark):
    # Only y varies over time in the example.
    dyn = np.array([name == "y" for name in FEATURES])
    # Right-closed grid. Last partial interval ends exactly at the prediction cutoff.
    ends = np.r_[np.arange(0.0, landmark, STEP), landmark]
    rows = f.loc[(f.times <= landmark) & (f.tte > landmark)]
    ids = rows.id.unique()
    pos = pd.Index(ids).get_indexer(rows.id)
    bins = np.searchsorted(ends, rows.times.to_numpy(), side="left")
    first = np.full(len(ids), len(ends), dtype=int)
    last = np.zeros(len(ids), dtype=int)
    np.minimum.at(first, pos, bins)
    np.maximum.at(last, pos, bins)
    # Compact leading invalid cells. Exclude steps after last visit, never interior gaps.
    width = int((last - first + 1).max())
    valid = np.arange(width)[None, :] <= (last - first)[:, None]
    t = ends[np.minimum(first[:, None] + np.arange(width), len(ends) - 1)]
    x = np.full((len(ids), width, len(FEATURES)), np.nan, dtype=np.float32)
    for i, b, v in zip(pos, bins - first[pos], rows[FEATURES].to_numpy(dtype=np.float32)):
        present = np.isfinite(v)
        x[i, b, present] = v[present]
    # Broadcast only known time-invariant baseline values; never carry dynamic values forward.
    x[:, :, ~dyn] = x[:, :1, ~dyn].copy()
    x[~valid] = np.nan
    t[~valid] = 0
    outcomes = subjects.loc[ids]
    return Prefix(
        ids,
        torch.from_numpy(x),
        torch.tensor(t, dtype=torch.float32).unsqueeze(-1),
        torch.from_numpy(valid),
        torch.tensor(outcomes.tte.to_numpy() - landmark, dtype=torch.float64),
        torch.tensor(outcomes.event.to_numpy(), dtype=torch.bool),
        landmark,
        HORIZON,
        max(LANDMARKS[-1], HORIZON),
        torch.from_numpy(dyn),
    )


def batch(p, device, stats=None):
    x = p.values.to(device)
    observed = torch.isfinite(x)
    if stats is None:
        count = observed.sum((0, 1)).clamp_min(1)
        center = x.nan_to_num().sum((0, 1)) / count
        sd = (((x - center).nan_to_num() ** 2).sum((0, 1)) / count).sqrt()
        stats = center, sd.masked_fill(sd < 1e-6, 1.0)
    x = ((x - stats[0]) / stats[1]).masked_fill(~observed, 0.0)
    return (x, observed, p.times.to(device), p.valid.to(device)), stats
