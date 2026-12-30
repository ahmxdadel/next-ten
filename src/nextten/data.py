"""Stream StatsBomb open data into one compact action table.

Raw JSON is ~12 GB, so each match is parsed in memory and only the fields the
model may see are kept. Fields that encode the future are deliberately never
read, e.g. `pass.shot_assist` / `pass.goal_assist` (known only after the shot).
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"
DATA = Path("data")

TYPES = ["pass", "cross", "corner", "free_kick", "throw_in", "goal_kick", "carry", "take_on",
         "shot", "shot_free_kick", "penalty", "tackle", "interception", "clearance", "keeper",
         "recovery", "dispossessed", "bad_touch", "foul", "own_goal"]
T = {name: i for i, name in enumerate(TYPES)}
SHOTS = [T["shot"], T["shot_free_kick"], T["penalty"]]
BODY = {"Head": 1, "Left Foot": 2, "Right Foot": 2, "Drop Kick": 2}  # 0 = other / unknown
PASS_KIND = {"Corner": "corner", "Free Kick": "free_kick", "Throw-in": "throw_in", "Goal Kick": "goal_kick"}
SHOT_KIND = {"Free Kick": "shot_free_kick", "Penalty": "penalty"}
DUEL_WON = {"Won", "Success", "Success In Play", "Success Out"}
KEEPER_KINDS = {"Collected", "Keeper Sweeper", "Punch", "Save", "Shot Saved", "Smother", "Penalty Saved"}
MIN_CARRY = 3.0  # yards; shorter carries are annotation noise


def fetch(path, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(BASE + path, timeout=60) as r:
                return json.load(r)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def convert_event(e):
    """Return (type, success, end_xy, body) for an on-ball event, or None to skip it."""
    kind, loc = e["type"]["name"], e.get("location")
    if kind == "Own Goal Against":
        return T["own_goal"], 0, loc or [3.0, 40.0], 0
    if loc is None:
        return None
    if kind == "Pass":
        p = e["pass"]
        name = PASS_KIND.get(p.get("type", {}).get("name"), "cross" if p.get("cross") else "pass")
        return T[name], int("outcome" not in p), p["end_location"], BODY.get(p.get("body_part", {}).get("name"), 0)
    if kind == "Carry":
        end = e["carry"]["end_location"]
        far = np.hypot(end[0] - loc[0], end[1] - loc[1]) >= MIN_CARRY
        return (T["carry"], 1, end, 2) if far else None
    if kind == "Shot":
        s = e["shot"]
        return (T[SHOT_KIND.get(s["type"]["name"], "shot")], int(s["outcome"]["name"] == "Goal"),
                s["end_location"], BODY.get(s["body_part"]["name"], 0))
    if kind == "Dribble":
        return T["take_on"], int(e["dribble"]["outcome"]["name"] == "Complete"), loc, 2
    if kind == "Duel" and e.get("duel", {}).get("type", {}).get("name") == "Tackle":
        return T["tackle"], int(e["duel"].get("outcome", {}).get("name") in DUEL_WON), loc, 2
    if kind == "Interception":
        return T["interception"], int(e["interception"]["outcome"]["name"] in DUEL_WON), loc, 2
    if kind == "Clearance":
        return T["clearance"], 1, loc, BODY.get(e.get("clearance", {}).get("body_part", {}).get("name"), 0)
    if kind == "Goal Keeper" and e.get("goalkeeper", {}).get("type", {}).get("name") in KEEPER_KINDS:
        return T["keeper"], 1, loc, 0
    if kind == "Ball Recovery":
        return T["recovery"], int(not e.get("ball_recovery", {}).get("recovery_failure", False)), loc, 0
    simple = {"Dispossessed": "dispossessed", "Miscontrol": "bad_touch", "Foul Committed": "foul"}
    return (T[simple[kind]], 0, loc, 0) if kind in simple else None


def seconds(e):
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_actions(events, home_id):
    rows = []
    for e in events:
        if e["period"] > 4:  # penalty shoot-out
            continue
        a = convert_event(e)
        if a is None:
            continue
        kind, ok, end, body = a
        x, y = (e.get("location") or [3.0, 40.0])[:2]
        rows.append((e["period"], seconds(e), int(e["team"]["id"] == home_id), e.get("player", {}).get("id", -1),
                     kind, ok, body, int(e.get("under_pressure", False)), x, y, end[0], end[1],
                     e.get("shot", {}).get("statsbomb_xg", np.nan)))
    df = pd.DataFrame(rows, columns=["period", "sec", "home", "player", "type", "ok", "body", "pressure",
                                     "x0", "y0", "x1", "y1", "sb_xg"])
    df[["x0", "x1"]] = df[["x0", "x1"]].clip(0, 120) / 120
    df[["y0", "y1"]] = df[["y0", "y1"]].clip(0, 80) / 80
    return df


def parse_minutes(events):
    """Minutes on the pitch and starting position for every player."""
    last = max(e["minute"] for e in events if e["period"] <= 4) + 1
    on, off, info = {}, {}, {}
    for e in events:
        kind, team = e["type"]["name"], e["team"]
        if kind == "Starting XI":
            for p in e["tactics"]["lineup"]:
                on[p["player"]["id"]] = 0
                info[p["player"]["id"]] = (p["player"]["name"], team["name"], p["position"]["name"])
        elif kind == "Substitution":
            new = e["substitution"]["replacement"]
            off[e["player"]["id"]] = on[new["id"]] = e["minute"]
            info[new["id"]] = (new["name"], team["name"], e["position"]["name"])
        elif kind in ("Foul Committed", "Bad Behaviour"):
            card = e.get(kind.lower().replace(" ", "_"), {}).get("card", {}).get("name")
            if card in ("Red Card", "Second Yellow"):
                off[e["player"]["id"]] = e["minute"]
    return pd.DataFrame([(p, *info[p], max(off.get(p, last) - start, 0)) for p, start in on.items()],
                        columns=["player", "name", "team", "position", "minutes"])


def process(m):
    events = fetch(f"events/{m['match_id']}.json")
    actions, minutes = parse_actions(events, m["home_id"]), parse_minutes(events)
    for df in (actions, minutes):
        df.insert(0, "match", m["match_id"])
    return actions, minutes


def list_matches():
    rows = []
    for c in fetch("competitions.json"):
        for m in fetch(f"matches/{c['competition_id']}/{c['season_id']}.json"):
            rows.append(dict(match_id=m["match_id"], date=m["match_date"], comp=c["competition_name"],
                             season=c["season_name"], gender=c["competition_gender"],
                             home_id=m["home_team"]["home_team_id"], home=m["home_team"]["home_team_name"],
                             away=m["away_team"]["away_team_name"], hs=m["home_score"], as_=m["away_score"]))
    return pd.DataFrame(rows).drop_duplicates("match_id").sort_values(["date", "match_id"], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, help="only the first N matches (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    matches = list_matches()
    if a.limit:
        matches = matches.tail(a.limit)
    actions, minutes = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (x, y) in enumerate(ex.map(process, matches.to_dict("records"), chunksize=4)):
            actions.append(x.astype({c: "float32" for c in ("sec", "x0", "y0", "x1", "y1", "sb_xg")} |
                                    {c: "int8" for c in ("period", "home", "type", "ok", "body", "pressure")}))
            minutes.append(y)
            if i % 250 == 0:
                print(i, "matches", flush=True)
    pd.concat(actions, ignore_index=True).to_parquet(DATA / "actions.parquet")
    pd.concat(minutes, ignore_index=True).to_parquet(DATA / "minutes.parquet")
    matches.to_parquet(DATA / "matches.parquet")


if __name__ == "__main__":
    main()
