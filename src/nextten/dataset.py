"""Labels, splits and features shared by every model."""
import numpy as np
import pandas as pd

from nextten.data import DATA, SHOTS, T

HORIZON = 10
SEED = 7
# Whole tournaments the models never see: tests transfer to new teams, players and dates.
UNSEEN = {("FIFA World Cup", "2022"), ("UEFA Euro", "2024"), ("Copa America", "2024"),
          ("African Cup of Nations", "2023"), ("Women's World Cup", "2023"), ("UEFA Women's Euro", "2025")}


def goal_flags(a):
    """(goal for home, goal for away) at each action."""
    scored = (np.isin(a.type, SHOTS) & (a.ok == 1)).to_numpy()
    own = (a.type == T["own_goal"]).to_numpy()
    home = (a.home == 1).to_numpy()
    return (scored & home) | (own & ~home), (scored & ~home) | (own & home)


def future_any(flag, group, horizon=HORIZON, include_current=False):
    """True where `flag` occurs in the next `horizon` rows of the same group.

    Strictly future by default. `include_current=True` reproduces the common
    labelling that also counts the current action, whose outcome is an input.
    """
    out = flag.copy() if include_current else np.zeros(len(flag), bool)
    for k in range(1, horizon + (not include_current)):
        out[:-k] |= flag[k:] & (group[k:] == group[:-k])
    return out


def future_chance(xg, group, horizon=HORIZON):
    """Chance that at least one of the next `horizon` shots goes in, given each shot's xG.

    A denoised version of the goal label: shots are ~10x more common than goals. Used only as a training target.
    """
    miss = np.zeros(len(xg))
    log = np.log1p(-np.minimum(xg, 0.98))
    for k in range(1, horizon + 1):
        miss[:-k] += np.where(group[k:] == group[:-k], log[k:], 0)
    return (1 - np.exp(miss)).astype("float32")


def load():
    a = pd.read_parquet(DATA / "actions.parquet")
    m = pd.read_parquet(DATA / "matches.parquet")
    group = (a.match * 10 + a.period).to_numpy()
    gh, ga = goal_flags(a)
    a["goal_home"], a["goal_away"] = gh, ga
    a["y_home"], a["y_away"] = future_any(gh, group), future_any(ga, group)
    xg, home, own = a.sb_xg.fillna(0).to_numpy(), a.home.to_numpy() == 1, (a.type == T["own_goal"]).to_numpy()
    a["q_home"] = future_chance(np.where(own & ~home, 1, xg * home), group)
    a["q_away"] = future_chance(np.where(own & home, 1, xg * ~home), group)
    # Score after this action, from the home side
    diff = pd.Series(gh.astype(int) - ga.astype(int)).groupby(a.match.to_numpy()).cumsum()
    a["diff"] = diff.clip(-3, 3).astype("int8").to_numpy()
    new = np.r_[True, group[1:] != group[:-1]]
    a["dt"] = np.where(new, 0, a.sec.diff().fillna(0).clip(0, 60)).astype("float32")
    a["group"] = group
    return a, split(m)


def split(m):
    m = m.copy()
    unseen = [(c, s) in UNSEEN for c, s in zip(m.comp, m.season)]
    r = np.random.default_rng(SEED).random(len(m))
    m["split"] = np.select([unseen, r < 0.12, r < 0.20], ["unseen", "test", "val"], "train")
    return m


GBDT_LAGS = 3
CATEGORICAL = [f"{c}{k}" for k in range(GBDT_LAGS) for c in ("type", "body")]


def tabular(a, lags=GBDT_LAGS):
    """VAEP-style table: the last `lags` actions seen from the acting team's side."""
    home, group = a.home.to_numpy(), a.group.to_numpy()
    f = {}
    for k in range(lags):
        idx = np.maximum(np.arange(len(a)) - k, 0)
        valid = group[idx] == group
        same = home[idx] == home
        get = lambda c: a[c].to_numpy()[idx].astype("float32")
        x0, y0, x1, y1 = (get(c) for c in ("x0", "y0", "x1", "y1"))
        x0, y0, x1, y1 = (np.where(same, v, 1 - v) for v in (x0, y0, x1, y1))
        dx, dy = (1 - x1) * 120, (0.5 - y1) * 80
        cols = dict(type=get("type"), body=get("body"), ok=get("ok"), pressure=get("pressure"), same=same,
                    dt=get("dt"), x0=x0, y0=y0, x1=x1, y1=y1, dist=np.hypot(dx, dy),
                    angle=np.arctan2(np.abs(dy), dx), move=np.hypot((x1 - x0) * 120, (y1 - y0) * 80))
        for name, v in cols.items():
            f[f"{name}{k}"] = np.where(valid, v, np.nan).astype("float32")
    f["diff"] = np.where(home == 1, a["diff"], -a["diff"]).astype("float32")
    f["clock"] = (a.period + a.sec / 2700).to_numpy("float32")
    return pd.DataFrame(f, index=a.index)


def acting_view(a, home_col, away_col):
    """Reorder (home, away) columns into (acting team, opponent)."""
    h, w = a[home_col].to_numpy(), a[away_col].to_numpy()
    is_home = a.home.to_numpy() == 1
    return np.where(is_home, h, w), np.where(is_home, w, h)
