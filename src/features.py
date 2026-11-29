"""Leakage-free features: everything is computed BEFORE the match, state is updated only afterwards.

Data: TML/Sackmann-format ATP tour-level match files (data/raw/tml-data/20??.csv).
"""
import glob
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

DATA = "data/raw/tml-data/20??.csv"
DATA_CHALLENGER = "data/raw/tml-data/20??_challenger.csv"
K = 32.0
SERVE_WINDOW = 30
SERIES = {"G": "Grand Slam", "M": "Masters 1000", "500": "ATP500", "250": "ATP250",
          "C": "Challenger", "D": "Davis Cup", "O": "Olympics", "F": "Tour Finals", "A": "Other"}
HOST = {  # tournament name -> host country (IOC code); neutral/team events are left out
    "Australian Open": "AUS", "Roland Garros": "FRA", "US Open": "USA", "Wimbledon": "GBR",
    "Miami Masters": "USA", "Indian Wells Masters": "USA", "Rome Masters": "ITA", "Cincinnati Masters": "USA",
    "Canada Masters": "CAN", "Monte Carlo Masters": "MON", "Monte Carlo": "MON", "Madrid Masters": "ESP",
    "Paris Masters": "FRA", "Shanghai Masters": "CHN", "Hamburg Masters": "GER", "Stuttgart Masters": "GER",
    "Barcelona": "ESP", "Washington": "USA", "Queen's Club": "GBR", "Tokyo": "JPN", "Kitzbuhel": "AUT",
    "Dubai": "UAE", "Rotterdam": "NED", "Delray Beach": "USA", "Doha": "QAT", "Vienna": "AUT",
    "Acapulco": "MEX", "Halle": "GER", "Stuttgart": "GER", "Stuttgart Outdoor": "GER", "Basel": "SUI",
    "Buenos Aires": "ARG", "Munich": "GER", "Gstaad": "SUI", "Marseille": "FRA", "Stockholm": "SWE",
    "Umag": "CRO", "Bastad": "SWE", "Auckland": "NZL", "Newport": "USA", "'s-Hertogenbosch": "NED",
    "''s-Hertogenbosch": "NED", "Estoril": "POR", "Houston": "USA", "Winston-Salem": "USA",
    "Winston Salem": "USA", "Hamburg": "GER", "St. Petersburg": "RUS", "Metz": "FRA", "Beijing": "CHN",
    "Moscow": "RUS", "Sydney": "AUS", "Bucharest": "ROU", "Memphis": "USA", "Chennai": "IND", "Lyon": "FRA",
    "Casablanca": "MAR", "Indianapolis": "USA", "Atlanta": "USA", "Montpellier": "FRA", "San Jose": "USA",
    "Eastbourne": "GBR", "Brisbane": "AUS", "Valencia": "ESP", "Adelaide": "AUS", "Adelaide-1": "AUS",
    "Adelaide-2": "AUS", "Los Angeles": "USA", "Nottingham": "GBR", "Vina del Mar": "CHI", "Bangkok": "THA",
    "Shanghai": "CHN", "Costa do Sauipe": "BRA", "Geneva": "SUI", "Zagreb": "CRO", "New Haven": "USA",
    "Santiago": "CHI", "Mallorca": "ESP", "Marrakech": "MAR", "Antwerp": "BEL", "Los Cabos": "MEX",
    "Palermo": "ITA", "Sopot": "POL", "Chengdu": "CHN", "Sao Paulo": "BRA", "Sofia": "BUL",
    "Amersfoort": "NED", "Belgrade": "SRB", "Kuala Lumpur": "MAS", "Nice": "FRA", "Long Island": "USA",
    "Rio De Janeiro": "BRA", "Rio de Janeiro": "BRA", "Scottsdale": "USA", "St. Poelten": "AUT",
    "Hong Kong": "HKG", "Cordoba": "ARG", "Milan": "ITA", "Bogota": "COL", "Dallas": "USA", "Pune": "IND",
    "Shenzhen": "CHN", "Copenhagen": "DEN", "Antalya": "TUR", "Istanbul": "TUR", "Quito": "ECU",
    "Las Vegas": "USA", "Johannesburg": "RSA", "Poertschach": "AUT", "Tashkent": "UZB", "Almaty": "KAZ",
    "Budapest": "HUN", "Hangzhou": "CHN", "Amsterdam": "NED", "Mumbai": "IND", "Astana": "KAZ",
    "Nur-Sultan": "KAZ", "Great Ocean Road Open": "AUS", "Murray River Open": "AUS", "Brussels": "BEL",
    "Dusseldorf": "GER", "New York": "USA", "New York Open": "USA", "San Diego": "USA", "Mexico City": "MEX",
    "Salvador": "BRA", "Toulouse": "FRA", "Warsaw": "POL", "Banja Luka": "BIH", "Cabo San Lucas": "MEX",
    "Cagliari": "ITA", "Cologne 1": "GER", "Cologne 2": "GER", "Florence": "ITA", "Melbourne": "AUS",
    "Naples": "ITA", "Marbella": "ESP", "Oeiras": "POR", "Parma": "ITA", "Sardinia": "ITA", "Seoul": "KOR",
    "Serbia": "SRB", "Singapore": "SGP", "Tel Aviv": "ISR", "Zhuhai": "CHN", "Brighton": "GBR",
    "Ho Chi Minh City": "VIE", "London": "GBR", "Orlando": "USA", "San Marino": "SMR", "Gijon": "ESP",
    "Athens": "GRE", "Athens Olympics": "GRE", "Beijing Olympics": "CHN", "London Olympics": "GBR",
    "Paris Olympics": "FRA", "Rio Olympics": "BRA", "Sydney Olympics": "AUS", "Tokyo Olympics": "JPN",
}
FEATURES = [
    "elo_diff", "selo_diff", "rank_diff_log", "form_diff", "h2h", "pts_diff_log",
    "exp_diff", "elo_dyn_diff", "sform_diff", "rest_diff",
    "age_diff", "ht_diff", "left_diff", "spw_diff", "rpw_diff",
    "ret_diff", "gs_sf_diff", "gs_title_diff", "seed_diff", "wc_diff", "qual_diff", "home_diff",
    "bo5", "surf_hard", "surf_clay", "surf_grass",
]


def load(seed: int = 0, include_challenger: bool = True) -> pd.DataFrame:
    """One row per match. Player_1/Player_2 are randomly assigned winner/loser (seeded) so labels are balanced.
    Walkovers/defaults stay in the frame (needed for the draw) but have played=False.
    Challenger matches (include_challenger=True) feed the player state (Elo, form, ...) but are not train/test rows."""
    files = sorted(glob.glob(DATA)) + (sorted(glob.glob(DATA_CHALLENGER)) if include_challenger else [])
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    d["Date"] = pd.to_datetime(d.tourney_date.astype(int).astype(str), format="%Y%m%d")
    d = d.sort_values(["Date", "tourney_id", "match_num"], kind="stable").reset_index(drop=True)
    score = d.score.fillna("")
    d["played"] = ~score.str.contains("W/O|DEF") & (score != "")

    def spw(p):  # share of own service points won
        return (d[f"{p}_1stWon"] + d[f"{p}_2ndWon"]) / d[f"{p}_svpt"].where(d[f"{p}_svpt"] > 0)

    sw, sl = spw("w"), spw("l")
    host = d.tourney_name.map(HOST)
    entry = lambda c: d[c].astype(str)
    seedcol = lambda c: pd.to_numeric(d[c], errors="coerce")
    swap = np.random.default_rng(seed).random(len(d)) < 0.5  # True: Player_1 = loser
    out = pd.DataFrame({
        "Tournament": d.tourney_name, "TID": d.tourney_id, "Date": d.Date,
        "Series": d.tourney_level.astype(str).map(SERIES).fillna("Other"),
        "Surface": d.surface, "Round": d["round"], "Best_of": d.best_of, "played": d.played,
        "Winner": d.winner_id, "WinnerName": d.winner_name,
        "RET": d.played & score.str.contains("RET"),  # the loser retired
    })
    for col, (w, l) in {
        "Player": (d.winner_id, d.loser_id), "Name": (d.winner_name, d.loser_name),
        "Rank": (d.winner_rank, d.loser_rank), "Pts": (d.winner_rank_points, d.loser_rank_points),
        "Age": (d.winner_age, d.loser_age), "Ht": (d.winner_ht, d.loser_ht),
        "Left": ((d.winner_hand == "L").astype(float), (d.loser_hand == "L").astype(float)),
        "SPW": (sw, sl), "RPW": (1 - sl, 1 - sw),
        "Seed": (seedcol("winner_seed"), seedcol("loser_seed")),
        "Wc": ((entry("winner_entry") == "WC").astype(float), (entry("loser_entry") == "WC").astype(float)),
        "Qual": (entry("winner_entry").isin(["Q", "LL"]).astype(float), entry("loser_entry").isin(["Q", "LL"]).astype(float)),
        "Home": ((d.winner_ioc == host).astype(float), (d.loser_ioc == host).astype(float)),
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
        self.ret = defaultdict(lambda: deque(maxlen=10))  # 1 if the player retired in that match
        self.gs_sf = defaultdict(int)  # Grand Slam semifinals played
        self.gs_title = defaultdict(int)

    def _rest(self, p, date, tid):
        ref = self.prev_date.get(p) if self.cur_tid.get(p) == tid else self.cur_date.get(p)
        return math.log1p(min((date - ref).days, 60)) if ref is not None else math.log1p(60)

    @staticmethod
    def _diff(x, y):
        return 0.0 if x != x or y != y else float(x - y)

    def row(self, a, b, s, bo, ia, ib, date, tid):
        """Feature vector from a's perspective.
        ia/ib: (rank, points, age, height, is_left, seed, is_wildcard, is_qualifier, is_home); rank/points <=0 or NaN = unknown."""
        known = lambda v: v if v == v and v > 0 else None
        ra, rb = known(ia[0]) or 500, known(ib[0]) or 500
        pa, pb = known(ia[1]), known(ib[1])
        la, lb = self.last[a], self.last[b]
        sfa, sfb = self.sform[(a, s)], self.sform[(b, s)]
        m = lambda q, default: np.mean(q) if q else default
        seed = lambda v: v if v == v and v > 0 else 40.0  # unseeded players count as seed 40
        return [
            self.elo[a] - self.elo[b], self.selo[(a, s)] - self.selo[(b, s)],
            math.log(rb / ra), m(la, .5) - m(lb, .5),
            np.tanh(self.h2h[(a, b)] / 3), math.log(pa / pb) if pa and pb else 0.0, len(la) - len(lb),
            self.elo_dyn[a] - self.elo_dyn[b], m(sfa, .5) - m(sfb, .5),
            self._rest(a, date, tid) - self._rest(b, date, tid),
            self._diff(ia[2], ib[2]), self._diff(ia[3], ib[3]) / 10, ia[4] - ib[4],
            (m(self.spw[a], .64) - m(self.spw[b], .64)) * 10, (m(self.rpw[a], .36) - m(self.rpw[b], .36)) * 10,
            m(self.ret[a], 0.) - m(self.ret[b], 0.),
            math.log1p(self.gs_sf[a]) - math.log1p(self.gs_sf[b]),
            math.log1p(self.gs_title[a]) - math.log1p(self.gs_title[b]),
            math.log(seed(ib[5]) / seed(ia[5])), ia[6] - ib[6], ia[7] - ib[7], ia[8] - ib[8],
            float(bo == 5), float(s == "Hard"), float(s == "Clay"), float(s == "Grass"),
        ]

    def update(self, a, b, s, ya, date, tid, stats_a=None, stats_b=None, ret=(False, False), gs_round=None):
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
        self.ret[a].append(float(ret[0])); self.ret[b].append(float(ret[1]))
        if gs_round in ("SF", "F"):
            if gs_round == "SF":
                self.gs_sf[a] += 1; self.gs_sf[b] += 1
            else:
                self.gs_title[a if ya else b] += 1
        for p, st in ((a, stats_a), (b, stats_b)):
            if st is not None and st[0] == st[0] and st[1] == st[1]:
                self.spw[p].append(st[0]); self.rpw[p].append(st[1])

    def snapshot(self, players):
        """Frozen copy for the given players only (saves memory)."""
        s = State()
        for p in players:
            s.elo[p] = self.elo[p]; s.last[p] = deque(self.last[p], maxlen=10)
            s.elo_dyn[p] = self.elo_dyn[p]; s.n[p] = self.n[p]
            s.ret[p] = deque(self.ret[p], maxlen=10); s.gs_sf[p] = self.gs_sf[p]; s.gs_title[p] = self.gs_title[p]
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
    """(rank, points, age, height, is_left, seed, is_wildcard, is_qualifier, is_home) of player `side` (1 or 2) from a match row."""
    return tuple(getattr(r, f"{c}_{side}") for c in ("Rank", "Pts", "Age", "Ht", "Left", "Seed", "Wc", "Qual", "Home"))


def build(d: pd.DataFrame, snapshots: bool = False, state: "State | None" = None):
    """Features per match (Player_1's perspective, y=1 if Player_1 wins).
    Unplayed matches (walkovers) get features but do not update any state.
    With snapshots=True, also returns the state at the start of each Grand Slam.
    Pass a fresh `state` to get the final player state (after the last match) in place."""
    st = state if state is not None else State()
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
            st.update(a, b, s, ya, r.Date, r.TID, (r.SPW_1, r.RPW_1), (r.SPW_2, r.RPW_2),
                      ret=(r.RET and not ya, r.RET and bool(ya)),
                      gs_round=r.Round if r.Series == "Grand Slam" else None)
    out = pd.DataFrame(rows, columns=FEATURES + ["y"])
    df = pd.concat([d.reset_index(drop=True), out], axis=1)
    return (df, snaps) if snapshots else df


def tour_level(df: pd.DataFrame) -> pd.DataFrame:
    """Rows used for training/evaluation: played tour-level matches (no walkovers, no Challengers)."""
    return df[df.played & (df.Series != "Challenger")]
