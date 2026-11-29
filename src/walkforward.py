"""Walk-forward backtest: for each year Y, train on data before Y-1 (validation = year Y-1), then predict year Y."""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import train
from features import FEATURES, build, load, tour_level
from simulate import backtest, summarize

FIRST, LAST, SEEDS = 2010, 2026, 3


def main():
    d = load()
    df, snaps = build(d, snapshots=True)
    played = tour_level(df)
    rng = np.random.default_rng(0)
    tourn, match = [], []
    for year in range(FIRST, LAST + 1):
        tr = played[(played.Date >= "2003-01-01") & (played.Date < f"{year - 1}-01-01")]
        va = played[played.Date.dt.year == year - 1]
        te = played[played.Date.dt.year == year]
        sd = tr[FEATURES].std() + 1e-9
        z = lambda a: (a[FEATURES] / sd).values
        ms = [train.fit(z(tr), tr.y.values, z(va), va.y.values, seed=s) for s in range(SEEDS)]
        p = np.mean([train.predict(m, z(te)) for m in ms], axis=0)
        elo = 1 / (1 + 10 ** (-te.elo_diff.values / 400))
        gs = (te.Series == "Grand Slam").values
        match.append({"year": year, "n": len(te), "nn": log_loss(te.y, p), "elo": log_loss(te.y, elo),
                      "n_gs": gs.sum(), "nn_gs": log_loss(te.y[gs], p[gs]), "elo_gs": log_loss(te.y[gs], elo[gs])})
        r = backtest(d, snaps, ms, sd.values.astype("float32"), {year}, rng)
        tourn.append(r)
        print(f"{year}: match logloss GS nn={match[-1]['nn_gs']:.4f} elo={match[-1]['elo_gs']:.4f}; "
              f"tournaments={len(r)}", flush=True)
    t, m = pd.concat(tourn), pd.DataFrame(match)
    t.to_csv("data/walkforward_tournaments.csv", index=False)
    m.to_csv("data/walkforward_matches.csv", index=False)
    print("\n=== Tournament level, all years ===")
    summarize(t, table=False)
    print("\n=== Match level (mean over years) ===")
    print(m[["nn", "elo", "nn_gs", "elo_gs"]].mean().round(4).to_string())
    print("years NN beats Elo (GS matches):", int((m.nn_gs < m.elo_gs).sum()), "of", len(m))


if __name__ == "__main__":
    main()
