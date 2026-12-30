"""Score every model on held-out matches. Uncertainty is resampled by match, not by action."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from nextten.dataset import SEED, acting_view, load
from nextten.model import predict
from nextten.train import restore


def losses(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(p, y, bins=20):
    """Calibration error over equal-count bins."""
    parts = np.array_split(np.argsort(p), bins)
    return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in parts) / len(p))


def bootstrap_mean(values, match, n=2000, seed=SEED):
    """95% interval for a per-action mean, resampling whole matches."""
    g = pd.DataFrame({"m": match, "v": values}).groupby("m").v.agg(["sum", "size"]).to_numpy()
    idx = np.random.default_rng(seed).integers(len(g), size=(n, len(g)))
    means = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def score(p, y, base):
    ll = losses(p, y).mean()
    return dict(log_loss=float(ll), skill=float(1 - ll / losses(np.full(len(y), base), y).mean()),
                auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)), ece=ece(p, y))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/nextten.pt")
    ap.add_argument("--baselines", default="models/baselines.parquet")
    args = ap.parse_args()
    a, m = load()
    s = a.match.map(m.set_index("match_id").split)
    te = s.isin(["test", "unseen"]).to_numpy()
    base = pd.read_parquet(args.baselines)
    a = a[te].reset_index(drop=True)
    a = a.merge(m[["match_id", "split", "gender", "comp", "season"]], left_on="match", right_on="match_id")
    p = predict(restore(args.model), a)
    a["p_home"], a["p_away"] = p[:, 0], p[:, 1]
    ps, pc = acting_view(a, "p_home", "p_away")
    ys, yc = (v.astype("float32") for v in acting_view(a, "y_home", "y_away"))
    pred = {n: (base[f"{n}_score"].to_numpy(), base[f"{n}_concede"].to_numpy())
            for n in ("base", "zone", "logistic", "gbdt", "gbdt_xg")}
    pred["transformer"] = (ps, pc)
    pred["average"] = tuple((g + t) / 2 for g, t in zip(pred["gbdt"], pred["transformer"]))
    ok = ~np.isnan(ps)  # periods shorter than one context window have no prediction
    res = {"unscored_actions": int((~ok).sum()), "slices": {}}
    slices = {"test": a.split == "test", "unseen": a.split == "unseen",
              "test_men": (a.split == "test") & (a.gender == "male"),
              "test_women": (a.split == "test") & (a.gender == "female"),
              "unseen_men": (a.split == "unseen") & (a.gender == "male"),
              "unseen_women": (a.split == "unseen") & (a.gender == "female")}
    for name, mask in slices.items():
        k = mask.to_numpy() & ok
        r = {"actions": int(k.sum()), "matches": int(a.match[k].nunique())}
        for j, (side, y) in enumerate((("score", ys), ("concede", yc))):
            r[side] = {"rate": float(y[k].mean())}
            for n, q in pred.items():
                r[side][n] = score(q[j][k], y[k], pred["base"][j][0])
            r[side]["gain_vs_gbdt"] = {}
            for n in ("logistic", "gbdt_xg", "transformer", "average"):  # positive = better than gradient boosting
                d = losses(pred["gbdt"][j][k], y[k]) - losses(pred[n][j][k], y[k])
                r[side]["gain_vs_gbdt"][n] = [float(d.mean()), *bootstrap_mean(d, a.match[k].to_numpy())]
        res["slices"][name] = r
    curve = {}
    k = (a.split == "test").to_numpy() & ok
    for n in ("logistic", "gbdt", "transformer", "average"):
        q = pred[n][0][k]
        curve[n] = [[float(q[i].mean()), float(ys[k][i].mean())] for i in np.array_split(np.argsort(q), 20)]
    res["calibration"] = curve
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(res, indent=1))
    a[["match", "p_home", "p_away"]].to_parquet("models/test_predictions.parquet")
    for name in ("test", "unseen"):
        print(name, res["slices"][name]["actions"], res["slices"][name]["matches"])
        for side in ("score", "concede"):
            r = res["slices"][name][side]
            print(pd.DataFrame({n: r[n] for n in pred}).T.round(5).to_string(), json.dumps(r["gain_vs_gbdt"], indent=1))


if __name__ == "__main__":
    main()
