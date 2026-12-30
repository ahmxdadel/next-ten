import numpy as np
import pandas as pd
import pytest
import torch

from nextten.data import DATA, T, convert_event, parse_actions
from nextten.dataset import future_any, goal_flags, tabular
from nextten.evaluate import bootstrap_mean, ece
from nextten.model import NextTen, Sequences, flip, predict, symmetric_logits
from nextten.ratings import action_values


def fake_actions(n=200, seed=0, groups=2):
    r = np.random.default_rng(seed)
    a = pd.DataFrame({
        "match": 1, "period": np.repeat(np.arange(1, groups + 1), n), "sec": np.tile(np.arange(n) * 2.0, groups),
        "home": r.integers(0, 2, n * groups), "player": 5, "type": r.integers(0, 8, n * groups),
        "ok": r.integers(0, 2, n * groups), "body": r.integers(0, 3, n * groups), "pressure": 0, "dt": 2.0,
        "diff": 0, **{c: r.random(n * groups) for c in ("x0", "y0", "x1", "y1")}})
    a["group"] = a.match * 10 + a.period
    a["goal_home"] = a["goal_away"] = a["y_home"] = a["y_away"] = False
    a["q_home"] = a["q_away"] = 0.0
    return a


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = NextTen(d=32, layers=2, heads=2, ctx=32).eval()
    torch.nn.init.normal_(m.head.weight, std=0.5)
    return m


def test_label_is_strictly_future_and_stops_at_half_time():
    goal = np.zeros(30, bool)
    goal[12] = True
    group = np.repeat([1, 2], [10, 20])
    assert np.flatnonzero(future_any(goal, group, 10)).tolist() == [10, 11]  # not 12 itself, not the first half
    assert future_any(goal, group, 10, include_current=True)[12]


def test_horizon_length():
    goal = np.zeros(30, bool)
    goal[25] = True
    assert np.flatnonzero(future_any(goal, np.zeros(30), 10)).tolist() == list(range(15, 25))


def test_own_goal_counts_for_the_other_team():
    a = pd.DataFrame({"type": [T["shot"], T["own_goal"]], "ok": [1, 0], "home": [1, 1]})
    home, away = goal_flags(a)
    assert home.tolist() == [True, False] and away.tolist() == [False, True]


def test_assist_flags_never_reach_the_model():
    e = {"type": {"name": "Pass"}, "location": [60, 40], "pass": {"end_location": [100, 40]}}
    hint = {**e, "pass": {**e["pass"], "goal_assist": True, "shot_assist": True}}
    assert convert_event(e) == convert_event(hint)


def test_shootout_and_short_carries_are_dropped():
    base = {"timestamp": "00:00:01.000", "team": {"id": 1}, "location": [60, 40]}
    carry = {**base, "type": {"name": "Carry"}, "period": 1}
    events = [{**carry, "carry": {"end_location": [61, 40]}}, {**carry, "carry": {"end_location": [80, 40]}},
              {**carry, "period": 5, "carry": {"end_location": [80, 40]}}]
    assert len(parse_actions(events, 1)) == 1


def test_transformer_cannot_see_the_future(model):
    b, _ = Sequences(fake_actions()).batch([0], 32)
    changed = {k: v.clone() for k, v in b.items()}
    changed["xy"][:, 20:] = 0.99
    changed["type"][:, 20:] = 0
    p, q = symmetric_logits(model, b), symmetric_logits(model, changed)
    assert torch.allclose(p[:, :20], q[:, :20], atol=1e-6)
    assert not torch.allclose(p[:, 20:], q[:, 20:], atol=1e-3)


def test_swapping_teams_swaps_predictions(model):
    b, _ = Sequences(fake_actions()).batch([0, 40], 32)
    assert torch.allclose(symmetric_logits(model, b), symmetric_logits(model, flip(b)).flip(-1), atol=1e-5)


def test_predict_covers_every_action_and_respects_period_breaks(model):
    a = fake_actions(n=101)
    p = predict(model, a)
    assert not np.isnan(p).any()
    second = predict(model, a[a.period == 2].reset_index(drop=True))
    assert np.allclose(p[101:], second, atol=1e-6)


def test_tabular_lags_do_not_cross_half_time():
    x = tabular(fake_actions(n=50))
    assert x.loc[50, "x01"] != x.loc[50, "x01"]  # NaN
    assert x.loc[50, "x00"] == x.loc[50, "x00"]


def test_scoring_is_worth_the_chance_that_was_missing():
    a = fake_actions(n=3, groups=1)
    a["home"] = [1, 1, 0]
    a.loc[1, "goal_home"] = True
    v = action_values(a, np.array([0.3, 0.01, 0.0]), np.array([0.1, 0.01, 0.2]))
    assert v == pytest.approx([0, 0.8, 0.2])


def test_ece_is_zero_only_when_calibrated():
    y = np.r_[np.zeros(80), np.ones(20)]
    assert ece(np.full(100, 0.2), y, bins=1) == pytest.approx(0)
    assert ece(np.full(100, 0.5), y, bins=1) == pytest.approx(0.3)


def test_bootstrap_interval_is_wider_when_actions_cluster_by_match():
    r = np.random.default_rng(0)
    v = np.repeat(r.normal(size=40), 100)
    lo, hi = bootstrap_mean(v, np.repeat(np.arange(40), 100))
    lo2, hi2 = bootstrap_mean(v, np.arange(4000))
    assert hi - lo > 5 * (hi2 - lo2)


@pytest.mark.skipif(not (DATA / "actions.parquet").exists(), reason="full dataset not built")
def test_goals_match_official_scores():
    a, m = pd.read_parquet(DATA / "actions.parquet"), pd.read_parquet(DATA / "matches.parquet").set_index("match_id")
    a["gh"], a["ga"] = goal_flags(a)
    g = a.groupby("match")[["gh", "ga"]].sum()
    assert (g.gh == m.hs.reindex(g.index)).all() and (g.ga == m.as_.reindex(g.index)).all()
