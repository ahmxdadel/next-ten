"""Causal transformer over match events, and the inference that respects team symmetry."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nextten.data import TYPES

N_NUM = 14
GRID = (20, 20)  # 6 x 4 yard cells for the end position
YARDS = (121, 81)  # one-yard bins; the last bin is the line itself, so "out of play" and "in the box" are exact


def acting_side(b):
    """Describe each action from the side of the team that made it, attacking x -> 1.

    Which team that was stays in `ref`, so nothing is lost, but the network no longer has to
    learn the same football twice, once per direction of play.
    """
    mine = b["ref"].bool()
    return {**b, "xy": torch.where(mine[..., None], b["xy"], 1 - b["xy"]), "diff": torch.where(mine, b["diff"], -b["diff"])}


def numeric(b):
    """Continuous inputs."""
    x0, y0, x1, y1 = b["xy"].unbind(-1)

    def goal(x, y, gx):
        dx, dy = (gx - x) * 1.2, (0.5 - y) * 0.8
        return torch.sqrt(dx * dx + dy * dy + 1e-6), dy.abs()

    d_for, w = goal(x1, y1, 1.0)
    d_against, _ = goal(x1, y1, 0.0)
    move = torch.sqrt(((x1 - x0) * 1.2) ** 2 + ((y1 - y0) * 0.8) ** 2 + 1e-6)
    return torch.stack([x0 - .5, y0 - .5, x1 - .5, y1 - .5, d_for, d_against, w, w / (d_for + .05),
                        w / (d_against + .05), move, torch.log1p(b["dt"]) / 2, b["diff"] / 3, b["clock"] - 2,
                        b["pressure"]], -1)


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        p = self.drop if self.training else 0.0
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        x = x + F.dropout(self.out(h.transpose(1, 2).reshape(b, t, d)), p)
        return x + F.dropout(self.ff(self.n2(x)), p)


class NextTen(nn.Module):
    """P(reference team scores), P(opponent scores) in the next ten actions, at every action."""

    def __init__(self, d=96, layers=3, heads=4, ctx=64, drop=0.05):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, ctx=ctx, drop=drop)
        # One id per (type, success, is-reference-team); body part separate
        self.event = nn.Embedding(len(TYPES) * 4, d)
        self.body = nn.Embedding(3, d)
        self.cell = nn.Embedding(GRID[0] * GRID[1], d)
        self.yard = nn.Embedding(2 * sum(YARDS), d)
        self.mix = nn.Sequential(nn.Linear(d + N_NUM, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 4)
        for p in (self.event, self.body, self.pos, self.cell, self.yard):
            nn.init.normal_(p.weight, std=0.02)
        nn.init.constant_(self.head.bias, -4.5)  # start at the base rate

    def heads_out(self, b):
        """Logits for goals (reference, opponent), then for shot quality (reference, opponent)."""
        mine = b["ref"].bool()
        b = acting_side(b)
        ev = b["type"] * 4 + b["ok"] * 2 + b["ref"]
        cx = (b["xy"][..., 2] * GRID[0]).long().clamp(0, GRID[0] - 1)
        cy = (b["xy"][..., 3] * GRID[1]).long().clamp(0, GRID[1] - 1)
        size = torch.tensor([120.0, 80.0, 120.0, 80.0])
        shift = torch.tensor([0, YARDS[0], sum(YARDS), sum(YARDS) + YARDS[0]])
        yard = (b["xy"] * size + 1e-3).long() + shift
        x = self.yard(yard).sum(-2) + self.event(ev) + self.body(b["body"]) + self.cell(cx * GRID[1] + cy)
        x = x + self.mix(torch.cat([x, numeric(b)], -1)) + self.pos.weight[: x.shape[1]]
        for block in self.blocks:
            x = block(x)
        z = self.head(self.norm(x))  # (acting, other) for goals, then for shot quality
        return torch.where(mine[..., None], z, z[..., [1, 0, 3, 2]])

    def forward(self, b):
        return self.heads_out(b)[..., :2]


def flip(b):
    """The same play seen from the other team."""
    return {**b, "xy": 1 - b["xy"], "ref": 1 - b["ref"], "diff": -b["diff"]}


def mirror(b):
    """Swap left and right wings."""
    xy = b["xy"].clone()
    xy[..., 1], xy[..., 3] = 1 - xy[..., 1], 1 - xy[..., 3]
    return {**b, "xy": xy}


def symmetric_logits(model, b):
    """Average both viewpoints so swapping the teams exactly swaps the outputs."""
    return (model(b) + model(flip(b)).flip(-1)) / 2


class Sequences:
    """Action table as tensors in home-team coordinates, cut into windows inside one period."""

    def __init__(self, a):
        home = a.home.to_numpy() == 1
        xy = a[["x0", "y0", "x1", "y1"]].to_numpy("float32")
        self.t = dict(
            xy=torch.from_numpy(np.where(home[:, None], xy, 1 - xy)),
            type=torch.tensor(a.type.to_numpy("int64")), ok=torch.tensor(a.ok.to_numpy("int64")),
            body=torch.tensor(a.body.to_numpy("int64")), ref=torch.from_numpy(home.astype("int64")),
            dt=torch.tensor(a.dt.to_numpy("float32")), diff=torch.tensor(a["diff"].to_numpy("float32")),
            clock=torch.tensor((a.period + a.sec / 2700).to_numpy("float32")),
            pressure=torch.tensor(a.pressure.to_numpy("float32")))
        self.y = torch.tensor(a[["y_home", "y_away", "q_home", "q_away"]].to_numpy("float32"))
        g = a.group.to_numpy()
        self.starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        self.ends = np.r_[self.starts[1:], len(g)]

    def windows(self, ctx, stride, offset=0):
        """(start, first scored position): each action is scored once, with >= ctx - stride of history."""
        out = []
        for s, e in zip(self.starts, self.ends):
            if e - s < ctx:
                continue
            w = np.arange(s + offset, e - ctx + 1, stride)
            out.append(np.r_[s, w, e - ctx])
        return np.unique(np.concatenate(out))

    def batch(self, start, ctx):
        idx = torch.as_tensor(start)[:, None] + torch.arange(ctx)
        return {k: v[idx] for k, v in self.t.items()}, self.y[idx]


@torch.inference_mode()
def predict(model, a, bs=512):
    """P(home scores), P(away scores) for every action, each with as much history as fits."""
    model.eval()
    ctx = model.cfg["ctx"]
    seq, out = Sequences(a), np.full((len(a), 2), np.nan, "float32")
    # Later windows overwrite the overlap, so write in order but only the second half (more history).
    starts = seq.windows(ctx, ctx // 2)
    first = np.isin(starts, seq.starts)
    for i in range(0, len(starts), bs):
        s = starts[i:i + bs]
        p = symmetric_logits(model, seq.batch(s, ctx)[0]).sigmoid().numpy()
        for st, f, q in zip(s, first[i:i + bs], p):
            lo = 0 if f else ctx // 2
            out[st + lo:st + ctx] = q[lo:]
    return out
