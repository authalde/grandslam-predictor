"""Predict a single match: python src/predict.py "Sinner" "Alcaraz" --surface Clay --best-of 5

Player state (Elo, form, H2H, rest days, ...) is replayed from all matches in data/raw/tml-data;
rank, points, age, height and handedness come from each player's most recent match.
Needs data/match_models.pt (run src/train.py first)."""
import argparse
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import torch

from features import State, build, load
from simulate import load_models


def find_player(d, query):
    """(id, name, rank, points, age, height, is_left, last_date) of the player matching `query` (substring, case-insensitive)."""
    sides = pd.concat([
        d[["Date", f"Player_{i}", f"Name_{i}", f"Rank_{i}", f"Pts_{i}", f"Age_{i}", f"Ht_{i}", f"Left_{i}"]]
        .set_axis(["Date", "id", "name", "rank", "pts", "age", "ht", "left"], axis=1) for i in (1, 2)])
    hit = sides[sides.name.str.contains(query, case=False, regex=False, na=False)]
    if hit.empty:
        sys.exit(f"No player matching '{query}'.")
    last = hit.sort_values("Date").groupby("name").tail(1).sort_values("Date")
    exact = last[last.name.str.lower() == query.lower()]
    pick = exact.iloc[-1] if len(exact) else last.iloc[-1]  # exact name wins, else the most recently active match
    if len(last) > 1 and not len(exact):
        others = ", ".join(last.name.iloc[::-1].iloc[1:4])
        print(f"'{query}' -> {pick['name']} (most recently active; also matches: {others}{', ...' if len(last) > 4 else ''})")
    return pick


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("player_a"); ap.add_argument("player_b")
    ap.add_argument("--surface", choices=["Hard", "Clay", "Grass"], default="Hard")
    ap.add_argument("--best-of", type=int, choices=[3, 5], default=3)
    ap.add_argument("--date", default=str(pd.Timestamp.today().date()), help="match date (default: today)")
    ap.add_argument("--rank-a", type=float); ap.add_argument("--rank-b", type=float)
    ap.add_argument("--points-a", type=float); ap.add_argument("--points-b", type=float)
    a = ap.parse_args()
    date = pd.Timestamp(a.date)

    d = load()
    pa, pb = find_player(d, a.player_a), find_player(d, a.player_b)
    if pa.id == pb.id:
        sys.exit("Both names match the same player.")
    st = State()
    build(d, state=st)

    def info(p, rank, pts):  # (rank, points, age, height, is_left, seed, wildcard, qualifier, home)
        age = p.age + (date - p.Date).days / 365.25
        return (rank or p["rank"], pts or p.pts, age, p.ht, p.left, np.nan, 0.0, 0.0, 0.0)

    x = np.array([st.row(pa.id, pb.id, a.surface, a.best_of, info(pa, a.rank_a, a.points_a),
                         info(pb, a.rank_b, a.points_b), date, "predict")], dtype="float32")
    ms, sd = load_models()
    with torch.no_grad():
        p = float(np.mean([torch.sigmoid(m(torch.tensor(x / sd)).squeeze(1)).item() for m in ms]))
    elo = 1 / (1 + 10 ** (-x[0][0] / 400))

    print(f"{pa['name']} vs {pb['name']}  ({a.surface}, best of {a.best_of}, {date.date()})")
    for p_, prob, e in ((pa, p, elo), (pb, 1 - p, 1 - elo)):
        print(f"  {p_['name']:24s} NN {prob:6.1%}   Elo {e:6.1%}   (rank {p_['rank']:.0f}, Elo {st.elo[p_.id]:.0f}, "
              f"last match {p_.Date.date()})")
    stale = (date - max(pa.Date, pb.Date)).days
    if stale > 60:
        print(f"Note: the latest match for these players is {stale} days old; rank and points may be out of date "
              f"(override with --rank-a/--rank-b/--points-a/--points-b).")


if __name__ == "__main__":
    main()
