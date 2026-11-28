"""Leakage-free features: everything is computed BEFORE the match, state is updated only afterwards.

Data: TML/Sackmann-format ATP tour-level match files (data/raw/tml-data/20??.csv).
"""
import glob
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

DATA = "data/raw/tml-data/20??.csv"
K = 32.0
SERVE_WINDOW = 30
SERIES = {"G": "Grand Slam", "M": "Masters 1000", "500": "ATP500", "250": "ATP250",
          "D": "Davis Cup", "O": "Olympics", "F": "Tour Finals", "A": "Other"}
FEATURES = [
    "elo_diff", "selo_diff", "rank_diff_log", "form_diff", "h2h", "pts_diff_log",
    "exp_diff", "elo_dyn_diff", "sform_diff", "rest_diff",
    "age_diff", "ht_diff", "left_diff", "spw_diff", "rpw_diff",
    "bo5", "surf_hard", "surf_clay", "surf_grass",
]


def load(seed: int = 0) -> pd.DataFrame:
    """One row per match. Player_1/Player_2 are randomly assigned winner/loser (seeded) so labels are balanced.
    Walkovers/defaults stay in the frame (needed for the draw) but have played=False."""
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(DATA))], ignore_index=True)
    d["Date"] = pd.to_datetime(d.tourney_date.astype(int).astype(str), format="%Y%m%d")
    d = d.sort_values(["Date", "tourney_id", "match_num"], kind="stable").reset_index(drop=True)
    score = d.score.fillna("")
    d["played"] = ~score.str.contains("W/O|DEF") & (score != "")

    def spw(p):  # share of own service points won
        return (d[f"{p}_1stWon"] + d[f"{p}_2ndWon"]) / d[f"{p}_svpt"].where(d[f"{p}_svpt"] > 0)

    sw, sl = spw("w"), spw("l")
    swap = np.random.default_rng(seed).random(len(d)) < 0.5  # True: Player_1 = loser
    out = pd.DataFrame({
        "Tournament": d.tourney_name, "TID": d.tourney_id, "Date": d.Date,
        "Series": d.tourney_level.astype(str).map(SERIES).fillna("Other"),
        "Surface": d.surface, "Round": d["round"], "Best_of": d.best_of, "played": d.played,
        "Winner": d.winner_id, "WinnerName": d.winner_name,
    })
    for col, (w, l) in {
        "Player": (d.winner_id, d.loser_id), "Name": (d.winner_name, d.loser_name),
        "Rank": (d.winner_rank, d.loser_rank), "Pts": (d.winner_rank_points, d.loser_rank_points),
        "Age": (d.winner_age, d.loser_age), "Ht": (d.winner_ht, d.loser_ht),
        "Left": ((d.winner_hand == "L").astype(float), (d.loser_hand == "L").astype(float)),
        "SPW": (sw, sl), "RPW": (1 - sl, 1 - sw),
    }.items():
        out[f"{col}_1"] = np.where(swap, l, w)
        out[f"{col}_2"] = np.where(swap, w, l)
    return out


class State:
    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.selo = defaultdict(lambda: 1500.0)  # (player, surface)
        self.last = defaultdict(lambda: deque(maxlen=10))
        self.h2h = defaultdict(int)  # (a,b) -> wins of a minus wins of b
        self.elo_dyn = defaultdict(lambda: 1500.0)  # Elo with K decaying by games played
        self.n = defaultdict(int)
        self.sform = defaultdict(lambda: deque(maxlen=10))  # (player, surface) results
        self.cur_tid, self.cur_date, self.prev_date = {}, {}, {}  # for rest days (tournament-level)
        self.spw = defaultdict(lambda: deque(maxlen=SERVE_WINDOW))
        self.rpw = defaultdict(lambda: deque(maxlen=SERVE_WINDOW))

    def _rest(self, p, date, tid):
        ref = self.prev_date.get(p) if self.cur_tid.get(p) == tid else self.cur_date.get(p)
        return math.log1p(min((date - ref).days, 60)) if ref is not None else math.log1p(60)

    @staticmethod
    def _diff(x, y):
        return 0.0 if x != x or y != y else float(x - y)

    def row(self, a, b, s, bo, ia, ib, date, tid):
        """Feature vector from a's perspective. ia/ib: (rank, points, age, height, is_left); rank/points <=0 or NaN = unknown."""
        known = lambda v: v if v == v and v > 0 else None
        ra, rb = known(ia[0]) or 500, known(ib[0]) or 500
        pa, pb = known(ia[1]), known(ib[1])
        la, lb = self.last[a], self.last[b]
        sfa, sfb = self.sform[(a, s)], self.sform[(b, s)]
        m = lambda q, default: np.mean(q) if q else default
        return [
            self.elo[a] - self.elo[b], self.selo[(a, s)] - self.selo[(b, s)],
            math.log(rb / ra), m(la, .5) - m(lb, .5),
            np.tanh(self.h2h[(a, b)] / 3), math.log(pa / pb) if pa and pb else 0.0, len(la) - len(lb),
            self.elo_dyn[a] - self.elo_dyn[b], m(sfa, .5) - m(sfb, .5),
            self._rest(a, date, tid) - self._rest(b, date, tid),
            self._diff(ia[2], ib[2]), self._diff(ia[3], ib[3]) / 10, ia[4] - ib[4],
            (m(self.spw[a], .64) - m(self.spw[b], .64)) * 10, (m(self.rpw[a], .36) - m(self.rpw[b], .36)) * 10,
            float(bo == 5), float(s == "Hard"), float(s == "Clay"), float(s == "Grass"),
        ]

    def update(self, a, b, s, ya, date, tid, stats_a=None, stats_b=None):
        ea = 1 / (1 + 10 ** ((self.elo[b] - self.elo[a]) / 400))
        self.elo[a] += K * (ya - ea); self.elo[b] -= K * (ya - ea)
        sa = 1 / (1 + 10 ** ((self.selo[(b, s)] - self.selo[(a, s)]) / 400))
        self.selo[(a, s)] += K * (ya - sa); self.selo[(b, s)] -= K * (ya - sa)
        self.last[a].append(ya); self.last[b].append(1 - ya)
        self.h2h[(a, b)] += 1 if ya else -1
        self.h2h[(b, a)] -= 1 if ya else -1
        # dynamic-K Elo (K = 250 / (games + 5)^0.4), per-player K
        ed = 1 / (1 + 10 ** ((self.elo_dyn[b] - self.elo_dyn[a]) / 400))
        ka, kb = 250 / (self.n[a] + 5) ** 0.4, 250 / (self.n[b] + 5) ** 0.4
        self.elo_dyn[a] += ka * (ya - ed); self.elo_dyn[b] -= kb * (ya - ed)
        self.n[a] += 1; self.n[b] += 1
        self.sform[(a, s)].append(ya); self.sform[(b, s)].append(1 - ya)
        for p in (a, b):
            if self.cur_tid.get(p) != tid:
                self.prev_date[p] = self.cur_date.get(p)
                self.cur_tid[p], self.cur_date[p] = tid, date
        for p, st in ((a, stats_a), (b, stats_b)):
            if st is not None and st[0] == st[0] and st[1] == st[1]:
                self.spw[p].append(st[0]); self.rpw[p].append(st[1])

    def snapshot(self, players):
        """Frozen copy for the given players only (saves memory)."""
        s = State()
        for p in players:
            s.elo[p] = self.elo[p]; s.last[p] = deque(self.last[p], maxlen=10)
            s.elo_dyn[p] = self.elo_dyn[p]; s.n[p] = self.n[p]
            s.spw[p] = deque(self.spw[p], maxlen=SERVE_WINDOW); s.rpw[p] = deque(self.rpw[p], maxlen=SERVE_WINDOW)
            if p in self.cur_date:
                s.cur_date[p] = self.cur_date[p]; s.cur_tid[p] = self.cur_tid[p]
                s.prev_date[p] = self.prev_date[p]
            for sf in ("Hard", "Clay", "Grass", "Carpet"):
                s.selo[(p, sf)] = self.selo[(p, sf)]
                s.sform[(p, sf)] = deque(self.sform[(p, sf)], maxlen=10)
            for q in players:
                s.h2h[(p, q)] = self.h2h[(p, q)]
        return s


def slam_fields(d: pd.DataFrame) -> dict:
    """(tournament, year) -> (index of first match, set of players)."""
    g = d[d.Series == "Grand Slam"]
    out = {}
    for (t, y), x in g.groupby(["Tournament", g.Date.dt.year]):
        out[(t, y)] = (x.index.min(), set(x.Player_1) | set(x.Player_2))
    return out


def info(r, side):
    """(rank, points, age, height, is_left) of player `side` (1 or 2) from a match row."""
    return tuple(getattr(r, f"{c}_{side}") for c in ("Rank", "Pts", "Age", "Ht", "Left"))


def build(d: pd.DataFrame, snapshots: bool = False):
    """Features per match (Player_1's perspective, y=1 if Player_1 wins).
    Unplayed matches (walkovers) get features but do not update any state.
    With snapshots=True, also returns the state at the start of each Grand Slam."""
    st = State()
    fields = slam_fields(d) if snapshots else {}
    starts = {i: k for k, (i, _) in fields.items()}
    snaps, rows = {}, []
    for i, r in enumerate(d.itertuples(index=False)):
        if i in starts:
            snaps[starts[i]] = st.snapshot(fields[starts[i]][1])
        a, b, s = r.Player_1, r.Player_2, r.Surface
        ya = 1.0 if r.Winner == a else 0.0
        rows.append(st.row(a, b, s, r.Best_of, info(r, 1), info(r, 2), r.Date, r.TID) + [ya])
        if r.played:
            st.update(a, b, s, ya, r.Date, r.TID, (r.SPW_1, r.RPW_1), (r.SPW_2, r.RPW_2))
    out = pd.DataFrame(rows, columns=FEATURES + ["y"])
    df = pd.concat([d.reset_index(drop=True), out], axis=1)
    return (df, snaps) if snapshots else df
