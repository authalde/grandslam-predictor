"""Leakage-freie Features: alles wird VOR dem Match berechnet, Update erst danach."""
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

CSV = "data/raw/atp_tennis/atp_tennis.csv"
K = 32.0
FEATURES = [
    "elo_diff", "selo_diff", "rank_diff_log", "form_diff", "h2h", "pts_diff_log",
    "exp_diff", "bo5", "surf_hard", "surf_clay", "surf_grass",
]


def load() -> pd.DataFrame:
    d = pd.read_csv(CSV, parse_dates=["Date"]).rename(columns={"Best of": "Best_of"})
    d["order"] = np.arange(len(d))
    return d.sort_values(["Date", "order"], kind="stable").reset_index(drop=True)


class State:
    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.selo = defaultdict(lambda: 1500.0)  # (spieler, belag)
        self.last = defaultdict(lambda: deque(maxlen=10))
        self.h2h = defaultdict(int)  # (a,b) -> Siege a minus Siege b

    def row(self, a, b, s, bo, ra, rb, pa, pb):
        """Featurevektor aus Sicht von a. ra/rb: Rang (<=0 = unbekannt), pa/pb: Punkte (<=0 = unbekannt)."""
        la, lb = self.last[a], self.last[b]
        ra = ra if ra > 0 else 500
        rb = rb if rb > 0 else 500
        pts = math.log(pa / pb) if pa > 0 and pb > 0 else 0.0
        return [
            self.elo[a] - self.elo[b], self.selo[(a, s)] - self.selo[(b, s)],
            math.log(rb / ra), (np.mean(la) if la else .5) - (np.mean(lb) if lb else .5),
            np.tanh(self.h2h[(a, b)] / 3), pts, len(la) - len(lb),
            float(bo == 5), float(s == "Hard"), float(s == "Clay"), float(s == "Grass"),
        ]

    def update(self, a, b, s, ya):
        ea = 1 / (1 + 10 ** ((self.elo[b] - self.elo[a]) / 400))
        self.elo[a] += K * (ya - ea); self.elo[b] -= K * (ya - ea)
        sa = 1 / (1 + 10 ** ((self.selo[(b, s)] - self.selo[(a, s)]) / 400))
        self.selo[(a, s)] += K * (ya - sa); self.selo[(b, s)] -= K * (ya - sa)
        self.last[a].append(ya); self.last[b].append(1 - ya)
        self.h2h[(a, b)] += 1 if ya else -1
        self.h2h[(b, a)] -= 1 if ya else -1

    def snapshot(self, players):
        """Eingefrorene Kopie nur für die gegebenen Spieler (spart Speicher)."""
        s = State()
        for p in players:
            s.elo[p] = self.elo[p]; s.last[p] = deque(self.last[p], maxlen=10)
            for sf in ("Hard", "Clay", "Grass", "Carpet"):
                s.selo[(p, sf)] = self.selo[(p, sf)]
            for q in players:
                s.h2h[(p, q)] = self.h2h[(p, q)]
        return s


def slam_fields(d: pd.DataFrame) -> dict:
    """(Turnier, Jahr) -> (Index des ersten Matches, Spielermenge)."""
    g = d[d.Series == "Grand Slam"]
    out = {}
    for (t, y), x in g.groupby(["Tournament", g.Date.dt.year]):
        out[(t, y)] = (x.index.min(), set(x.Player_1) | set(x.Player_2))
    return out


def build(d: pd.DataFrame, snapshots: bool = False):
    """Features pro Match (Sicht Player_1, y=1 wenn Player_1 gewinnt).
    Mit snapshots=True zusätzlich Zustände zu Beginn jedes Grand Slams."""
    st = State()
    fields = slam_fields(d) if snapshots else {}
    starts = {i: k for k, (i, _) in fields.items()}
    snaps, rows = {}, []
    for i, r in enumerate(d.itertuples(index=False)):
        if i in starts:
            snaps[starts[i]] = st.snapshot(fields[starts[i]][1])
        a, b, s = r.Player_1, r.Player_2, r.Surface
        ya = 1.0 if r.Winner == a else 0.0
        rows.append(st.row(a, b, s, r.Best_of, r.Rank_1, r.Rank_2, r.Pts_1, r.Pts_2) + [ya])
        st.update(a, b, s, ya)
    out = pd.DataFrame(rows, columns=FEATURES + ["y"])
    df = pd.concat([d.reset_index(drop=True), out], axis=1)
    return (df, snaps) if snapshots else df
