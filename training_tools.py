import json

import numpy as np
import pandas as pd
import torch
from torch.utils.checkpoint import checkpoint

from data_load import batch
from metrics import assess, breslow_survival, concordance
from model import dynamic_survival_loss_with_imputation


def outputs(model, x, visible, t, pad):
    _, risk, tte, hat, _ = model(x, visible, t, pad)
    return risk, tte, hat


def train_step(model, optimizer, packed):
    p, (truth, observed, t, pad), _, dyn, duration, event = packed
    hide = (torch.rand_like(truth) < 0.15) & observed & dyn
    visible = observed & ~hide
    raw = truth.masked_fill(~visible, 0.0)
    # Chunk only the neural forward pass. Keep the entire Cox risk set together.
    parts = []
    for chunk in zip(*(v.split(128) for v in (raw, visible, t, pad))):
        if len(raw) > 128:
            parts.append(checkpoint(outputs, model, *chunk, use_reentrant=False))
        else:
            parts.append(outputs(model, *chunk))
    risk, tte, hat = (torch.cat(z) for z in zip(*parts))
    loss = dynamic_survival_loss_with_imputation(
        risk, tte, duration, event, pad.sum(1), t / p.scale, hat, truth, hide, alpha=1.0, beta=1.0
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite joint loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def predict(model, tensors, scale):
    model.eval()
    result = []
    for x, obs, t, pad in zip(*(v.split(128) for v in tensors)):
        risk, tte, _ = outputs(model, x, obs, t, pad)
        last = torch.arange(len(x), device=x.device), pad.sum(1) - 1
        result.append(torch.cat((risk[last][:, None], tte[last][:, None] * scale), 1).cpu())
    return torch.cat(result).numpy()


def train_one(model, optimizer, prefixes, fit_ids, early_ids, epochs):
    fit, early = [], []
    for prefix in prefixes:
        p = prefix.subset(fit_ids)
        if not len(p) or not p.event.any():
            continue
        tensors, stats = batch(p, "cpu")
        duration = (p.duration + p.landmark).to("cpu", torch.float32) / p.scale
        fit.append((p, tensors, stats, p.dynamic.to("cpu"), duration, p.event.to("cpu")))
        val = prefix.subset(early_ids)
        if len(val) > 1 and val.event.any():
            early.append((val, batch(val, "cpu", stats)[0]))
    if not early:
        raise ValueError("No eligible early-stop events. Check the subject split.")
    best_cidx, best_epoch, history = -np.inf, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = [train_step(model, optimizer, p) for p in fit]
        scores = [concordance(v, predict(model, x, v.scale)[:, 0]) for v, x in early]
        score = float(np.nanmean(scores))
        if not np.isfinite(score):
            raise ValueError("No comparable early-stop pairs")
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation_c=score))
        if score > best_cidx:
            best_cidx, best_epoch = score, epoch
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= 20:
            break
    model.load_state_dict(best_model_state)
    return best_epoch, history, fit


def evaluate(model, fit, prefixes, test_ids, folder):
    metrics, predictions, scales = [], [], {}
    for p, tensors, stats, *_ in fit:
        scales[str(p.landmark)] = [a.cpu().tolist() for a in stats]
        test = next(v for v in prefixes if v.landmark == p.landmark).subset(test_ids)
        if not len(test):
            continue
        train_pred = predict(model, tensors, p.scale)
        pred = predict(model, batch(test, "cpu", stats)[0], p.scale)
        survival = breslow_survival(p, train_pred[:, 0], pred[:, 0], test.grid)
        metrics.append(
            dict(landmark=p.landmark, horizon=p.horizon, **assess(p, test, survival, pred[:, 0]))
        )
        frame = pd.DataFrame(
            dict(
                id=test.ids,
                landmark=p.landmark,
                event=test.event.numpy(),
                remaining=test.duration.numpy(),
                log_risk=pred[:, 0],
                tte_pred=pred[:, 1],
                survival_horizon=survival[:, -1],
            )
        )
        predictions.append(frame)
        np.savez_compressed(
            folder / f"survival_{p.landmark}.npz",
            ids=np.asarray(test.ids, dtype="U"),
            times=test.grid,
            survival=survival,
        )
    pd.concat(predictions).to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    (folder / "scaling.json").write_text(json.dumps(scales, indent=2), encoding="utf-8")
