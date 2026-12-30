"""Everything the transformer has to beat: zone table, logistic regression, gradient boosting."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nextten.dataset import CATEGORICAL, SEED, acting_view, load, tabular


class ZoneTable:
    """Goal rate by where the ball ends up on a 16x12 grid, and whether the action succeeded."""

    def key(self, a):
        x = np.minimum((a.x1.to_numpy() * 16).astype(int), 15)
        y = np.minimum((a.y1.to_numpy() * 12).astype(int), 11)
        return (x * 12 + y) * 2 + a.ok.to_numpy()

    def fit(self, a, y, prior=200):
        k = self.key(a)
        n, s = np.bincount(k, minlength=384), np.bincount(k, y, minlength=384)
        self.p = (s + prior * y.mean()) / (n + prior)
        return self

    def predict(self, a):
        return self.p[self.key(a)]


def fit_logistic(x, y, n=1_000_000):
    idx = np.random.default_rng(SEED).choice(len(x), min(n, len(x)), replace=False)
    num = [c for c in x if c not in CATEGORICAL]
    pre = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), CATEGORICAL), (StandardScaler(), num))
    model = make_pipeline(pre, LogisticRegression(C=0.1, max_iter=300))
    return model.fit(x.iloc[idx].fillna(-1), y[idx])


def fit_gbdt(x, y, xv, yv, rounds=1500, seed=SEED):
    """`y` may be soft (shot-quality target); early stopping always uses the real goals in `yv`."""
    cat = [c for c in CATEGORICAL if c in x] + [c for c in x if c.startswith("type") and c not in CATEGORICAL]
    params = dict(objective="cross_entropy", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.6,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, seed=seed, verbose=-1)
    d = lgb.Dataset(x, y, categorical_feature=cat, params=params)
    return lgb.train(params, d, rounds, [lgb.Dataset(xv, yv, reference=d)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def fit_best(a, x, train, val, path):
    """The winning recipe: gradient boosting on the average of the goal and shot-quality labels."""
    labels = zip(("score", "concede"), acting_view(a, "y_home", "y_away"), acting_view(a, "q_home", "q_away"))
    for side, y, q in labels:
        g = fit_gbdt(x[train], ((y + q) / 2)[train], x[val], y[val].astype("float32"))
        g.save_model(f"{path}_{side}.txt", num_iteration=g.best_iteration)


def predict_best(a, path):
    """P(home scores), P(away scores) after every action."""
    x = tabular(a)
    own, other = (lgb.Booster(model_file=f"{path}_{side}.txt").predict(x) for side in ("score", "concede"))
    home = a.home.to_numpy() == 1
    return np.where(home, own, other), np.where(home, other, own)


def main():
    a, m = load()
    s = a.match.map(m.set_index("match_id").split).to_numpy()
    tr, va, te = s == "train", s == "val", np.isin(s, ["test", "unseen"])
    x = tabular(a)
    out = pd.DataFrame(index=np.flatnonzero(te))
    Path("models").mkdir(exist_ok=True)
    chance = acting_view(a, "q_home", "q_away")
    for side, y, q in zip(("score", "concede"), acting_view(a, "y_home", "y_away"), chance):
        y = y.astype("float32")
        g = fit_gbdt(x[tr], y[tr], x[va], y[va])
        g.save_model(f"models/gbdt_{side}.txt", num_iteration=g.best_iteration)
        out[f"gbdt_{side}"] = g.predict(x[te])
        print(side, "gbdt rounds", g.best_iteration, "val", g.best_score["valid_0"]["cross_entropy"], flush=True)
        # Same trees, same extra target the transformer gets: both labels averaged
        g = fit_gbdt(x[tr], (y[tr] + q[tr]) / 2, x[va], y[va])
        g.save_model(f"models/gbdt_xg_{side}.txt", num_iteration=g.best_iteration)
        out[f"gbdt_xg_{side}"] = g.predict(x[te])
        print(side, "gbdt+xg rounds", g.best_iteration, "val", g.best_score["valid_0"]["cross_entropy"], flush=True)
        out[f"base_{side}"] = y[tr].mean()
        out[f"zone_{side}"] = ZoneTable().fit(a[tr], y[tr]).predict(a[te])
        out[f"logistic_{side}"] = fit_logistic(x[tr], y[tr]).predict_proba(x[te].fillna(-1))[:, 1]
    out.astype("float32").to_parquet("models/baselines.parquet")


if __name__ == "__main__":
    main()
