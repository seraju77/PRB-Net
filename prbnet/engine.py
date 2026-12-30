"""Training and inference."""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import METHODS, TrainConfig
from .metrics import auroc
from .models import AlarmNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def forward(model, alarms, index, train=False):
    """Run a network on some alarms; returns its outputs and the beat-timing target."""
    c = model.config
    u, target = alarms.batch(index, train, c.reference)
    earlier = alarms.batch(index, train, False, earlier=True)[0] if c.siamese else None
    return model(u, earlier), target


@torch.no_grad()
def predict(model, alarms, index=None, batch_size=256):
    """Alarm logits, evaluated on the window that ends at the alarm."""
    model.eval()
    index = np.arange(len(alarms)) if index is None else index
    parts = torch.as_tensor(index, device=alarms.device).split(batch_size)
    return np.concatenate([forward(model, alarms, i)[0]["logit"].float().cpu().numpy() for i in parts])


@torch.no_grad()
def beat_evidence(model, alarms, index, batch_size=256):
    """p_k, q_k and v_k per 40 ms frame, each of shape (alarms, 250)."""
    model.eval()
    parts = [forward(model, alarms, i)[0] for i in torch.as_tensor(index, device=alarms.device).split(batch_size)]
    return {k: torch.cat([o[k] for o in parts]).float().cpu().numpy() for k in ("beat", "local", "evidence")}


def loss_fn(out, y, target, model_config, cfg):
    """L = L_alarm + lambda * L_beat."""
    a, b = cfg.label_smoothing
    loss = F.binary_cross_entropy_with_logits(out["logit"], y * a + b)
    if model_config.beat_timing:
        weight = torch.tensor(cfg.beat_pos_weight, device=y.device)
        loss = loss + cfg.beat_loss_weight * F.binary_cross_entropy_with_logits(
            out["beat_logit"].float(), target, pos_weight=weight)
    return loss


def train_one(method, alarms, y, record, fold_of, fold, seed, cfg=TrainConfig()):
    """Train one network on all folds but ``fold``.

    A tenth of the training records selects the epoch. Returns the model and its log
    (epoch, training loss, validation AUROC).
    """
    set_seed(100 * fold + seed)
    rng = np.random.default_rng(1000 + 100 * fold + seed)
    rest = np.flatnonzero(fold_of != fold)
    records = np.unique(record[rest])
    held_out = set(rng.choice(records, max(len(records) // 10, 2), replace=False))
    is_val = np.array([r in held_out for r in record[rest]])
    train_idx, val_idx = rest[~is_val], rest[is_val]

    device, labels = alarms.device, torch.tensor(y, dtype=torch.float32, device=alarms.device)
    model = AlarmNet(METHODS[method]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), cfg.max_lr / 2, weight_decay=cfg.weight_decay)
    steps = max(len(train_idx) // cfg.batch_size, 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg.max_lr, total_steps=steps * cfg.epochs, pct_start=0.2)

    best, state, log = -1.0, None, []
    for epoch in range(cfg.epochs):
        model.train()
        order, total = rng.permutation(train_idx), 0.0
        for s in range(steps):
            i = torch.tensor(order[s * cfg.batch_size:(s + 1) * cfg.batch_size], device=device)
            out, target = forward(model, alarms, i, train=True)
            loss = loss_fn(out, labels[i], target, model.config, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            schedule.step()
            total += loss.item()
        score = auroc(y[val_idx], predict(model, alarms, val_idx))
        log.append((epoch + 1, total / steps, score))
        if not score <= best:
            best, state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, log
