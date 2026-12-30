"""Train the transformer. CPU-friendly: ~500k parameters, every action is a target."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from nextten.dataset import load
from nextten.model import NextTen, Sequences, flip, mirror, predict


def bce(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit(train, val, out, epochs=10, bs=128, lr=2e-3, seed=0, augment=True, chance_weight=1.0, ema=0.998, **cfg):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = NextTen(**cfg)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema))  # goals are rare, so gradients are noisy
    ctx = model.cfg["ctx"]
    seq, yv = Sequences(train), val[["y_home", "y_away"]].to_numpy("float32")
    decay = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": other, "weight_decay": 0}], lr=lr)
    steps = epochs * (len(seq.windows(ctx, ctx)) // bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + epochs, pct_start=0.1)
    best, log, t0 = math.inf, [], time.time()
    for ep in range(epochs):
        model.train()
        starts = rng.permutation(seq.windows(ctx, ctx, offset=int(rng.integers(ctx))))
        total = n = 0
        for i in range(0, len(starts), bs):
            b, y = seq.batch(starts[i:i + bs], ctx)
            if augment and rng.random() < 0.5:
                b, y = flip(b), y[..., [1, 0, 3, 2]]
            if augment and rng.random() < 0.5:
                b = mirror(b)
            z = model.heads_out(b)
            goal = F.binary_cross_entropy_with_logits(z[..., :2], y[..., :2])
            chance = F.binary_cross_entropy_with_logits(z[..., 2:], y[..., 2:])
            loss = goal + chance_weight * chance
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            average.update_parameters(model)
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            total, n = total + goal.item(), n + 1
        p = predict(average.module, val)
        row = dict(epoch=ep, train=total / n, val=bce(p, yv), minutes=(time.time() - t0) / 60)
        log.append(row)
        print({k: round(v, 5) for k, v in row.items()}, flush=True)
        if row["val"] < best:
            best = row["val"]
            torch.save({"cfg": model.cfg, "state": average.module.state_dict(), "log": log}, out)
    Path(out).with_suffix(".json").write_text(json.dumps(log, indent=1))
    return restore(out)


def restore(path):
    ck = torch.load(path, weights_only=True)
    model = NextTen(**ck["cfg"])
    model.load_state_dict(ck["state"])
    return model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="models/nextten.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--chance-weight", type=float, default=1.0, help="weight of the shot-quality target; 0 = goals only")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(exist_ok=True, parents=True)
    actions, m = load()
    s = actions.match.map(m.set_index("match_id").split)
    fit(actions[s == "train"].reset_index(drop=True), actions[s == "val"].reset_index(drop=True), a.out,
        epochs=a.epochs, ctx=a.ctx, d=a.d, layers=a.layers, seed=a.seed, augment=not a.no_augment,
        chance_weight=a.chance_weight)


if __name__ == "__main__":
    main()
