"""Match model: feature building, training (train <2020, val 2020-22), test (2023+), comparison with baselines."""
import sys
sys.path.insert(0, "src")
import numpy as np
import torch
from torch import nn
from sklearn.metrics import log_loss, accuracy_score

from features import FEATURES, build, load

TRAIN_END, VAL_END = "2020-01-01", "2023-01-01"  # train <2020, val 2020-22, test >=2023


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        # Antisymmetry: P(A beats B) = 1 - P(B beats A)
        return self.f(x) - self.f(self.flip(x))

    @staticmethod
    def flip(x):
        s = x.clone()
        s[:, SIGNED] = -s[:, SIGNED]
        return s


SIGNED = [i for i, c in enumerate(FEATURES) if c not in ("bo5", "surf_hard", "surf_clay", "surf_grass")]


def fit(X, y, Xv, yv, seed=0, epochs=60):
    torch.manual_seed(seed)
    m = Net(X.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    X, y, Xv, yv = map(lambda a: torch.tensor(a, dtype=torch.float32), (X, y, Xv, yv))
    best, state = 9, None
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(len(X)).split(512):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(m(X[idx]).squeeze(1), y[idx]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = nn.functional.binary_cross_entropy_with_logits(m(Xv).squeeze(1), yv).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state)
    return m.eval()


def predict(m, X):
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(X, dtype=torch.float32)).squeeze(1)).numpy()


def main():
    df = build(load())
    print("Label balance (Player_1 wins):", df.y.mean().round(3))
    tr = df[(df.Date < TRAIN_END) & (df.Date >= "2003-01-01")]  # Elo burn-in 2000-02
    va = df[(df.Date >= TRAIN_END) & (df.Date < VAL_END)]
    te = df[df.Date >= VAL_END]
    mu, sd = tr[FEATURES].mean(), tr[FEATURES].std() + 1e-9
    mu[:] = 0  # no centering: antisymmetric features stay symmetric around 0
    z = lambda a: ((a[FEATURES] - mu) / sd).values
    ms = [fit(z(tr), tr.y.values, z(va), va.y.values, seed=s) for s in range(5)]
    p = np.mean([predict(m, z(te)) for m in ms], axis=0)
    pv = np.mean([predict(m, z(va)) for m in ms], axis=0)
    print(f"VAL 2020-22 (all matches, n={len(va)}): NN logloss={log_loss(va.y, pv):.4f}  acc={accuracy_score(va.y, pv > .5):.4f}")
    gv = (va.Series == "Grand Slam").values
    print(f"VAL 2020-22 (Grand Slams, n={gv.sum()}): NN logloss={log_loss(va.y[gv], pv[gv]):.4f}  acc={accuracy_score(va.y[gv], pv[gv] > .5):.4f}")
    gs = (te.Series == "Grand Slam").values
    ev = lambda name, q, mask: print(f"{name:14s} logloss={log_loss(te.y[mask], q[mask]):.4f}  acc={accuracy_score(te.y[mask], q[mask] > .5):.4f}")
    # Baselines
    elo = 1 / (1 + 10 ** (-te.elo_diff.values / 400))
    rank = 1 / (1 + np.exp(-te.rank_diff_log.values * 1.0))
    odds = te[(te.Odd_1 > 1) & (te.Odd_2 > 1)]
    for lab, mask in [("all matches", np.ones(len(te), bool)), ("Grand Slams", gs)]:
        print(f"--- Test 2023+: {lab} (n={mask.sum()})")
        ev("NN", p, mask); ev("Elo", elo, mask); ev("Rank", rank, mask)
    print("--- Odds comparison (only matches with odds):")
    m = (te.Odd_1 > 1).values & (te.Odd_2 > 1).values
    q = (1 / te.Odd_1.where(m, 2)) / (1 / te.Odd_1.where(m, 2) + 1 / te.Odd_2.where(m, 2))
    ev("NN", p, m); ev("Odds", q.values, m)
    torch.save({"models": [m.state_dict() for m in ms], "sd": sd.values.astype("float32")}, "data/match_models.pt")


if __name__ == "__main__":
    main()
