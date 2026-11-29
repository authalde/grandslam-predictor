"""Tournament simulation (Monte Carlo) over the reconstructed draw + backtest against baselines."""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import torch

from features import FEATURES, build, info, load, slam_fields
from train import Net

ROUNDS = ["R128", "R64", "R32", "R16", "QF", "SF", "F"]
N_SIMS = 20000
FLOOR = 1 / (2 * N_SIMS)


def load_models():
    ck = torch.load("data/match_models.pt", weights_only=False)
    ms = []
    for sd in ck["models"]:
        m = Net(len(FEATURES)); m.load_state_dict(sd); ms.append(m.eval())
    return ms, ck["sd"]


def bracket(t: pd.DataFrame):
    """Draw as a tree: leaf = player name, node = (left, right). Missing earlier-round matches (walkovers) -> leaf."""
    t = t.assign(r=t.Round.map(ROUNDS.index))
    won = {}  # player -> [(round, match index)] of matches won
    for i, m in t.iterrows():
        won.setdefault(m.Winner, []).append((m.r, i))

    def node_of(match_i):
        m = t.loc[match_i]
        kids = []
        for p in (m.Player_1, m.Player_2):
            prev = [(r, j) for r, j in won.get(p, []) if r < m.r]
            kids.append(node_of(max(prev)[1]) if prev else p)
        return tuple(kids)

    final = t[t.r == t.r.max()]
    return node_of(final.index[-1]), final.iloc[-1].Winner


def players_of(node):
    return [node] if isinstance(node, str) else players_of(node[0]) + players_of(node[1])


def sim(node, idx, P, rng):
    if isinstance(node, str):
        return np.full(N_SIMS, idx[node])
    a, b = sim(node[0], idx, P, rng), sim(node[1], idx, P, rng)
    return np.where(rng.random(N_SIMS) < P[a, b], a, b)


def backtest(d, snaps, ms, sd, years, rng):
    """Simulate every finished Grand Slam in `years` with models `ms`; returns one row per tournament."""
    res = []
    names = {**dict(zip(d.Player_1, d.Name_1)), **dict(zip(d.Player_2, d.Name_2))}
    for (name, year), (i0, field) in sorted(slam_fields(d).items(), key=lambda kv: kv[1][0]):
        if year not in years:
            continue
        t = d.loc[d.Series.eq("Grand Slam") & d.Date.dt.year.eq(year) & d.Tournament.eq(name)]
        if "F" not in set(t.Round):
            continue  # tournament not finished yet
        node, champ = bracket(t)
        pl = sorted(set(players_of(node)))
        idx = {p: k for k, p in enumerate(pl)}
        st = snaps[(name, year)]
        surf, bo = t.Surface.mode()[0], int(t.Best_of.mode()[0])
        # rank/points from the first appearance in the tournament
        pinfo = {}
        for m in t.itertuples():
            pinfo.setdefault(m.Player_1, info(m, 1)); pinfo.setdefault(m.Player_2, info(m, 2))
        n = len(pl)
        X = np.array([st.row(a, b, surf, bo, pinfo[a], pinfo[b], t.Date.min(), t.TID.iloc[0])
                      for a in pl for b in pl], dtype=np.float32) / sd
        with torch.no_grad():
            Pnn = np.mean([torch.sigmoid(m(torch.tensor(X)).squeeze(1)).numpy() for m in ms], axis=0).reshape(n, n)
        raw = pd.DataFrame(X * sd, columns=FEATURES)
        Pelo = (1 / (1 + 10 ** (-raw.elo_diff.values / 400))).reshape(n, n)
        Prank = (1 / (1 + np.exp(-raw.rank_diff_log.values))).reshape(n, n)
        row = {"tournament": f"{name} {year}", "winner": names[champ]}
        for lab, P in [("nn", Pnn), ("elo", Pelo), ("rank", Prank)]:
            w = sim(node, idx, P, rng)
            prob = np.bincount(w, minlength=n) / N_SIMS
            order = (-prob).argsort()
            row[f"p_{lab}"] = max(prob[idx[champ]], FLOOR)
            row[f"rank_{lab}"] = int(np.where(order == idx[champ])[0][0]) + 1
            row[f"fav_{lab}"] = f"{names[pl[order[0]]]} ({prob[order[0]]:.0%})"
        res.append(row)
    return pd.DataFrame(res)


def summarize(r, table=True):
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if table:
        print(r[["tournament", "winner", "p_nn", "rank_nn", "fav_nn", "p_elo", "rank_elo", "p_rank", "rank_rank"]].round(3).to_string(index=False))
    print(f"\nTournaments: {len(r)}")
    for lab in ("nn", "elo", "rank"):
        print(f"{lab:5s} mean log score={-np.log(r[f'p_{lab}']).mean():.3f}  "
              f"Top-1={np.mean(r[f'rank_{lab}'] == 1):.2f}  Top-5={np.mean(r[f'rank_{lab}'] <= 5):.2f}  "
              f"mean rank of winner={r[f'rank_{lab}'].mean():.1f}")


def main():
    d = load()
    df, snaps = build(d, snapshots=True)
    ms, sd = load_models()
    r = backtest(d, snaps, ms, sd, range(2023, 3000), np.random.default_rng(0))
    summarize(r)
    r.to_csv("data/backtest_results.csv", index=False)


if __name__ == "__main__":
    main()
