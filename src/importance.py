"""Permutation importance: how much does the log loss rise when one feature is shuffled? (test set 2023+)"""
import sys
sys.path.insert(0, "src")
import numpy as np
from sklearn.metrics import log_loss

from features import FEATURES, build, load, tour_level
from simulate import load_models
from train import predict

DESCRIPTION = {
    "elo_diff": "Elo rating difference (K=32)",
    "elo_dyn_diff": "Elo difference with K decaying by games played",
    "selo_diff": "Elo difference on this surface",
    "rank_diff_log": "log ratio of ATP ranks",
    "pts_diff_log": "log ratio of ATP ranking points",
    "form_diff": "win rate over last 10 matches",
    "sform_diff": "win rate over last 10 matches on this surface",
    "h2h": "head-to-head record (tanh-scaled)",
    "exp_diff": "difference in recent match count (last 10 window)",
    "rest_diff": "days since last tournament (log, capped 60)",
    "age_diff": "age difference",
    "ht_diff": "height difference",
    "left_diff": "left-handed (1) vs right-handed (0)",
    "spw_diff": "rolling share of own service points won (30 matches)",
    "rpw_diff": "rolling share of return points won (30 matches)",
    "ret_diff": "share of the last 10 matches ended by own retirement",
    "gs_sf_diff": "Grand Slam semifinals played so far (log)",
    "gs_title_diff": "Grand Slam titles so far (log)",
    "seed_diff": "log ratio of seeds (unseeded = 40)",
    "wc_diff": "wildcard entry", "qual_diff": "qualifier / lucky loser",
    "home_diff": "playing in own country",
    "bo5": "best-of-5 match",
    "surf_hard": "hard court", "surf_clay": "clay court", "surf_grass": "grass court",
}


def main(repeats=10):
    df = build(load())
    te = tour_level(df)[lambda x: x.Date >= "2023-01-01"]
    ms, sd = load_models()
    X = (te[FEATURES].values / sd).astype(np.float32)
    y, gs = te.y.values, (te.Series == "Grand Slam").values
    pred = lambda a: np.mean([predict(m, a) for m in ms], axis=0)
    base, base_gs = log_loss(y, pred(X)), log_loss(y[gs], pred(X)[gs])
    rng = np.random.default_rng(0)
    rows = []
    for j, f in enumerate(FEATURES):
        inc, inc_gs = [], []
        for _ in range(repeats):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            p = pred(Xp)
            inc.append(log_loss(y, p) - base); inc_gs.append(log_loss(y[gs], p[gs]) - base_gs)
        rows.append((f, np.mean(inc), np.mean(inc_gs)))
    print(f"baseline log loss: all={base:.4f}  Grand Slams={base_gs:.4f}\n")
    print(f"{'feature':15s} {'all':>8s} {'GS':>8s}  description")
    for f, a, g in sorted(rows, key=lambda r: -r[1]):
        print(f"{f:15s} {a:+8.4f} {g:+8.4f}  {DESCRIPTION[f]}")


if __name__ == "__main__":
    main()
