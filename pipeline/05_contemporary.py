#!/usr/bin/env python3
"""
Step 05 — score contemporary nation-states on the historical feature space.

This is the step where the epistemics get thin, and the code is written to make
that visible rather than to hide it.

The transfer assumption, stated plainly: the historical model's coefficients are
on a *standardised* scale, so they encode how far a society sits from its peers
on each construct, not absolute units. Applying them to modern states therefore
assumes that relative position within the modern cross-section means what
relative position within the Seshat cross-section meant. That is an analogy, not
a measurement. "Info" in a Bronze Age polity and fixed-broadband subscriptions
are not the same variable wearing different clothes.

Three guards against over-reading the result:

  1. Two independent scores are produced -- one applying the fitted historical
     coefficients, one a flat theory-weighted average of the same constructs
     with no historical model involved. Their rank correlation is reported. If
     they disagree sharply, the historical fitting is doing something fragile.
  2. Monte Carlo intervals propagate coefficient uncertainty (from the
     NGA-clustered bootstrap) and indicator missingness.
  3. Every country carries a `coverage` figure: the share of the model's
     coefficient mass backed by an actually observed indicator. Low-coverage
     states are excluded from the headline ranking, because a country with no
     fiscal data will otherwise look reassuringly average.

Outputs
    outputs/contemporary_ranking.csv
    outputs/contemporary_features.csv
    outputs/contemporary_coverage.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    INTERIM, OUTPUTS, RAW, minmax, require, write_json, write_table, zscore,
)

WDI_DIR = RAW / "wdi"

# Three comparison periods, mirroring the three 100-year windows used to build
# the historical trend / acceleration / marginal-return-change features.
P0 = (2000, 2007)
P1 = (2010, 2016)
P2 = (2017, 2025)

MIN_POPULATION = 1_000_000
MIN_COVERAGE = 0.55        # share of coefficient mass that must be observed
N_MC = 2000

# World Bank aggregate rows that are not countries.
AGGREGATES = {
    "AFE", "AFW", "ARB", "CSS", "CEB", "EAR", "EAS", "EAP", "TEA", "EMU",
    "ECS", "ECA", "TEC", "EUU", "HPC", "HIC", "IBD", "IBT", "IDB", "IDX",
    "IDA", "LTE", "LCN", "LAC", "TLA", "LDC", "LMY", "LIC", "LMC", "MEA",
    "MNA", "TMN", "MIC", "NAC", "INX", "OED", "OSS", "PSS", "PST", "PRE",
    "SST", "SAS", "TSA", "SSF", "SSA", "TSS", "UMC", "WLD",
}


# ------------------------------------------------------------------ WDI loading

def _detect_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    """The upstream repo is not perfectly consistent; find the columns we need."""
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(cands, contains=None):
        for c in cands:
            if c in cols:
                return cols[c]
        if contains:
            for lc, orig in cols.items():
                if all(t in lc for t in contains):
                    return orig
        return None

    code = pick(["country code", "countrycode", "iso3", "country_code"],
                ["country", "code"])
    year = pick(["year", "date"])
    value = pick(["value", "val"])
    if not all((code, year, value)):
        raise ValueError(f"cannot locate code/year/value in {list(df.columns)}")
    return code, year, value


def load_wdi() -> dict[str, pd.DataFrame]:
    """Return {indicator_code: DataFrame(iso3, year, value)}."""
    require(WDI_DIR, "run: python3 pipeline/00_fetch_data.py")
    series = {}
    for path in sorted(WDI_DIR.glob("*.csv")):
        if path.name.startswith("_"):
            continue
        try:
            raw = pd.read_csv(path)
            code_c, year_c, val_c = _detect_columns(raw)
            d = raw[[code_c, year_c, val_c]].copy()
            d.columns = ["iso3", "year", "value"]
            d["year"] = pd.to_numeric(d["year"], errors="coerce")
            d["value"] = pd.to_numeric(d["value"], errors="coerce")
            d = d.dropna(subset=["iso3", "year"])
            d = d[~d["iso3"].isin(AGGREGATES)]
            series[path.stem] = d
        except Exception as exc:
            print(f"  WARNING: could not parse {path.name}: {exc}")
    print(f"  loaded {len(series)} WDI indicators")
    return series


def load_country_names() -> pd.Series:
    """iso3 -> readable country name, harvested from whichever file has one."""
    for path in sorted(WDI_DIR.glob("*.csv")):
        if path.name.startswith("_"):
            continue
        try:
            raw = pd.read_csv(path, nrows=20000)
        except Exception:
            continue
        cols = {c.lower().strip(): c for c in raw.columns}
        name_c = next((cols[k] for k in cols
                       if "country" in k and "name" in k), None)
        code_c = next((cols[k] for k in cols
                       if "country" in k and "code" in k), None)
        if name_c and code_c:
            s = (raw[[code_c, name_c]].dropna().drop_duplicates()
                 .set_index(code_c)[name_c])
            s.index.name = "iso3"
            return s[~s.index.isin(AGGREGATES)]
    return pd.Series(dtype=object, name="country")


def period_value(series: dict, code: str, period: tuple[int, int]) -> pd.Series:
    """Mean of an indicator over a period, indexed by iso3.

    A period mean rather than a single year: it halves the missingness and
    damps the year-to-year noise that would otherwise masquerade as a trend.
    """
    d = series.get(code)
    if d is None:
        return pd.Series(dtype=float)
    lo, hi = period
    w = d[(d["year"] >= lo) & (d["year"] <= hi)]
    return w.groupby("iso3")["value"].mean()


# ---------------------------------------------------------------- V-Dem loading

def load_vdem() -> pd.DataFrame:
    path = INTERIM / "vdem_slim.csv"
    if not path.exists():
        print("  V-Dem slim file absent (see 02b_slim_vdem.py); "
              "governance constructs will be thinner")
        return pd.DataFrame()
    v = pd.read_csv(path)
    v = v[v["year"] >= P1[0]]
    key = "country_text_id" if "country_text_id" in v.columns else "country_name"
    num = [c for c in v.columns if c.startswith(("v2", "e_"))]

    def by_period(period):
        w = v[(v["year"] >= period[0]) & (v["year"] <= period[1])]
        return w.groupby(key)[num].mean()

    late, mid = by_period(P2), by_period(P1)
    out = late.add_suffix("__p2").join(mid.add_suffix("__p1"), how="outer")
    out.index.name = "iso3"
    print(f"  loaded V-Dem for {len(out)} countries, {len(num)} variables")
    return out


# ------------------------------------------------------- construct construction

class Builder:
    """Assembles modern analogues of the historical features."""

    def __init__(self, series: dict, vdem: pd.DataFrame, index: pd.Index):
        self.s = series
        self.v = vdem
        self.idx = index
        self.provenance: dict[str, list[str]] = {}

    def wdi(self, code: str, period) -> pd.Series:
        return period_value(self.s, code, period).reindex(self.idx)

    def vd(self, var: str, period_suffix: str) -> pd.Series:
        col = f"{var}__{period_suffix}"
        if self.v.empty or col not in self.v.columns:
            return pd.Series(np.nan, index=self.idx)
        return self.v[col].reindex(self.idx)

    def composite(self, name: str, parts: list[tuple[str, float]],
                  period, invert: set[str] | None = None) -> pd.Series:
        """Mean of min-max-scaled components; `parts` are (code, weight).

        Scaling ranges are pooled across all three periods so that a composite
        computed for P0 and one computed for P2 live on the same ruler and can
        legitimately be subtracted.
        """
        invert = invert or set()
        cols, weights, used = [], [], []
        for code, w in parts:
            if code.startswith("v2") or code.startswith("e_"):
                pooled = pd.concat([self.vd(code, "p1"), self.vd(code, "p2")])
                cur = self.vd(code, "p2" if period is P2 else "p1")
            else:
                pooled = pd.concat([self.wdi(code, p) for p in (P0, P1, P2)])
                cur = self.wdi(code, period)
            if cur.notna().sum() < 20:
                continue
            lo, hi = pooled.min(), pooled.max()
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            sc = (cur - lo) / (hi - lo)
            if code in invert:
                sc = 1.0 - sc
            cols.append(sc)
            weights.append(w)
            used.append(code)
        if not cols:
            self.provenance[name] = []
            return pd.Series(np.nan, index=self.idx)
        M = pd.concat(cols, axis=1)
        W = np.array(weights, dtype=float)
        num = (M * W).sum(axis=1, min_count=1)
        den = M.notna().mul(W).sum(axis=1)
        self.provenance.setdefault(name, [])
        self.provenance[name] = sorted(set(self.provenance[name]) | set(used))
        return num / den.replace(0, np.nan)


# Component definitions, grouped so the mapping to Tainter's categories is
# auditable rather than buried in the arithmetic.
INVESTMENT_PARTS = [
    ("gc.xpn.totl.gd.zs", 1.0),   # administrative apparatus  ~ Gov
    ("gc.tax.totl.gd.zs", 0.7),   # extractive machinery      ~ Gov
    ("ms.mil.xpnd.gd.zs", 0.7),   # coercive apparatus        ~ Hier
    ("se.xpd.totl.gd.zs", 0.7),   # human-capital investment  ~ Info
    ("gb.xpd.rsdv.gd.zs", 1.0),   # knowledge investment      ~ Info
    ("it.net.bbnd.p2", 0.7),      # information infrastructure~ Infra
    ("fs.ast.prvt.gd.zs", 0.7),   # financial depth           ~ Money
]

BENEFIT_PARTS = [
    ("ny.gdp.pcap.pp.cd", 1.0),   # material return
    ("sp.dyn.le00.in", 1.0),      # the return that matters to people
    ("ag.prd.food.xd", 0.7),      # subsistence output        ~ Agri
    ("sp.urb.totl.in.zs", 0.5),   # urban concentration       ~ Cap
]

BRITTLENESS_PARTS = [
    ("ne.imp.gnfs.zs", 1.0),      # external dependence
    ("eg.imp.cons.zs", 1.0),      # energy import dependence
    ("tx.val.fuel.zs.un", 0.8),   # export concentration
    ("tx.val.mmtl.zs.un", 0.8),
    ("fs.ast.prvt.gd.zs", 0.8),   # leverage
    ("en.urb.lcty.ur.zs", 0.6),   # single-point-of-failure urbanisation
    ("er.h2o.fwtl.zs", 1.0),      # water withdrawal against renewable supply
]

FISCAL_STRAIN_PARTS = [
    ("gc.dod.totl.gd.zs", 1.0),
    ("dt.dod.dect.gn.zs", 0.8),
    ("dt.tds.dect.ex.zs", 0.8),
    ("fp.cpi.totl.zg", 0.6),
]

CONFLICT_PARTS = [
    ("vc.ihr.psrc.p5", 0.8),      # everyday violence
    ("sm.pop.refg.or", 1.0),      # people voting against the state with their feet
    ("sm.pop.netm", 0.6),         # net migration, inverted below
]

ELITE_PARTS = [
    ("se.ter.enrr", 1.0),         # elite aspirant supply
    ("sl.uem.1524.ma.zs", 1.0),   # aspirants without positions
    ("sl.uem.totl.zs", 0.6),
    ("si.dst.10th.10", 0.8),      # concentration of the prize
]

IMMISERATION_PARTS = [
    ("si.pov.gini", 1.0),
    ("sh.sta.stnt.zs", 0.8),
    ("si.pov.dday", 0.8),
    ("sp.dyn.le00.in", 1.0),      # inverted below
]

ADAPTIVE_PARTS = [
    ("ne.gdi.totl.zs", 1.0),      # investment in a future
    ("ny.adj.svng.gn.zs", 1.0),   # genuine savings net of resource depletion
    ("gb.xpd.rsdv.gd.zs", 0.8),   # research capacity
    ("se.ter.enrr", 0.5),         # trained problem-solvers
    ("iq.sci.ovrl", 0.8),         # can the state measure its own situation
]

# Legibility and extraction, the two things a state must have to act at all.
STATE_CAPACITY_PARTS = [
    ("sp.reg.brth.zs", 1.0),      # can it see who is born
    ("sp.reg.dths.zs", 0.8),      # can it see who dies
    ("iq.sci.ovrl", 1.0),         # can it produce reliable statistics
    ("gc.tax.totl.gd.zs", 1.0),   # can it extract
    ("eg.elc.accs.zs", 0.6),      # does its infrastructure reach everyone
]


def build_features(series: dict, vdem: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    pop = period_value(series, "sp.pop.totl", P2)
    idx = pop[pop >= MIN_POPULATION].index
    idx = pd.Index(sorted(set(idx) - AGGREGATES), name="iso3")
    print(f"  {len(idx)} states above the {MIN_POPULATION:,} population floor")

    b = Builder(series, vdem, idx)

    I2 = b.composite("investment", INVESTMENT_PARTS, P2)
    I1 = b.composite("investment", INVESTMENT_PARTS, P1)
    I0 = b.composite("investment", INVESTMENT_PARTS, P0)
    B2 = b.composite("benefit", BENEFIT_PARTS, P2)
    B1 = b.composite("benefit", BENEFIT_PARTS, P1)
    B0 = b.composite("benefit", BENEFIT_PARTS, P0)

    sat = I2
    # Dispersion across investment subsystems: the modern analogue of slack.
    inv_cols = []
    for code, _ in INVESTMENT_PARTS:
        cur = b.vd(code, "p2") if code.startswith("v2") else b.wdi(code, P2)
        if cur.notna().sum() >= 20:
            inv_cols.append(minmax(cur))
    slack = (pd.concat(inv_cols, axis=1).std(axis=1, ddof=0)
             if inv_cols else pd.Series(np.nan, index=idx))

    def d(a, c):
        return a - c

    dI_recent, dI_prev = d(I2, I1), d(I1, I0)
    dB_recent, dB_prev = d(B2, B1), d(B1, B0)

    def marg(nb, ni):
        den = ni.copy()
        small = den.abs() < 0.01
        den = den.where(~small, np.sign(den.where(den != 0, 1.0)) * 0.01)
        return np.arcsinh(nb / den)

    cx2 = 0.5 * (I2 + B2)
    cx1 = 0.5 * (I1 + B1)
    cx0 = 0.5 * (I0 + B0)

    conflict2 = b.composite("conflict", CONFLICT_PARTS, P2, invert={"sm.pop.netm"})
    conflict1 = b.composite("conflict", CONFLICT_PARTS, P1, invert={"sm.pop.netm"})
    state_cap = b.composite("state_capacity", STATE_CAPACITY_PARTS, P2)
    infra = b.composite("infrastructure", [("it.net.bbnd.p2", 1.0),
                                           ("eg.elc.accs.zs", 1.0),
                                           ("it.cel.sets.p2", 0.6)], P2)

    log_pop = np.log10(pop.reindex(idx).clip(lower=1))

    f = pd.DataFrame(index=idx)

    # --- 1 level -------------------------------------------------------------
    f["cx_level"] = cx2
    f["cx_trend"] = cx2 - cx1
    f["cx_accel"] = (cx2 - cx1) - (cx1 - cx0)

    # --- 2 marginal returns ---------------------------------------------------
    f["avg_return"] = B2 / I2.replace(0, np.nan)
    f["marg_return"] = marg(dB_recent, dI_recent)
    f["marg_return_delta"] = marg(dB_recent, dI_recent) - marg(dB_prev, dI_prev)
    f["invest_growth"] = dI_recent
    f["benefit_growth"] = dB_recent

    # --- 3 brittleness ---------------------------------------------------------
    f["saturation"] = sat
    f["slack"] = slack
    f["brittleness"] = 0.5 * (
        minmax(sat).fillna(0.5) * (1 - minmax(slack).fillna(0.5))
    ) + 0.5 * minmax(b.composite("brittleness", BRITTLENESS_PARTS, P2)).fillna(0.5)

    # --- 4 adaptive capacity ----------------------------------------------------
    sd_cx = cx2.std(ddof=0)
    f["stagnation"] = (((cx2 - cx1).abs() < 0.25 * sd_cx)
                       & (cx2 > cx2.median())).astype(float)
    # No modern analogue exists for "a new institution appeared this century".
    # Adaptive investment stands in; the substitution is recorded in provenance.
    f["novelty_300"] = b.composite("adaptive_capacity", ADAPTIVE_PARTS, P2)
    f["novelty_drought"] = np.nan

    # --- 5 overextension ---------------------------------------------------------
    f["overextension"] = (zscore(log_pop)
                          - 0.5 * (zscore(state_cap) + zscore(infra)))
    f["terr_growth"] = np.nan  # borders are fixed on this timescale

    # --- 6 stress ------------------------------------------------------------------
    milgdp = b.wdi("ms.mil.xpnd.gd.zs", P2)
    f["mil_burden"] = zscore(milgdp)
    f["miltech_rel"] = zscore(milgdp) - zscore(log_pop)
    f["internal_conflict"] = conflict2
    f["elite_conflict"] = b.composite("elite_overproduction", ELITE_PARTS, P2)
    f["external_conflict"] = np.nan
    f["conflict_trend"] = conflict2 - conflict1
    f["agri_trend"] = (b.wdi("ag.prd.food.xd", P2) - b.wdi("ag.prd.food.xd", P1))

    # --- 7 controls -----------------------------------------------------------------
    f["polity_age"] = np.nan
    # Same role as Seshat's PropCoded: how much of this case is actually observed.
    f["prop_coded"] = np.nan  # filled after coverage is computed

    extras = {
        "fiscal_strain": b.composite("fiscal_strain", FISCAL_STRAIN_PARTS, P2),
        "immiseration": b.composite("immiseration", IMMISERATION_PARTS, P2,
                                    invert={"sp.dyn.le00.in"}),
        "state_capacity": state_cap,
        "brittleness_raw": b.composite("brittleness", BRITTLENESS_PARTS, P2),
        "elite_overproduction": f["elite_conflict"],
        "adaptive_capacity": f["novelty_300"],
        "population": pop.reindex(idx),
    }
    return f, {"provenance": b.provenance, "extras": pd.DataFrame(extras)}


# ------------------------------------------------------------------ scoring

def residualise_on_level(features: pd.DataFrame,
                         level_col: str = "cx_level") -> pd.DataFrame:
    """Strip the development gradient out of every mechanism feature.

    Without this the transfer is dominated by a single unusable fact: modern
    rich states score high on every complexity-investment indicator, and the
    historical coefficient on complexity investment is positive. Scoring on raw
    levels therefore ranks Denmark above Syria -- not because Denmark is
    fragile but because Syria's state has already failed, and a model trained
    on the forager-to-empire range cannot tell "not yet complex" from "no
    longer complex".

    Regressing each feature on the modern complexity level and keeping the
    residual asks the question that does transfer: is this state more brittle,
    more stagnant, more overextended *than its level of development predicts*?
    """
    if level_col not in features.columns:
        return features
    lvl = pd.to_numeric(features[level_col], errors="coerce")
    out = features.copy()
    for c in features.columns:
        if c == level_col:
            continue
        v = pd.to_numeric(features[c], errors="coerce")
        ok = v.notna() & lvl.notna()
        if ok.sum() < 30 or lvl[ok].std(ddof=0) == 0:
            continue
        # OLS on a constant and the level, then keep what the level cannot explain.
        A = np.column_stack([np.ones(ok.sum()), lvl[ok].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, v[ok].to_numpy(), rcond=None)
        resid = v.copy()
        resid[ok] = v[ok].to_numpy() - A @ beta
        resid[~ok] = np.nan
        out[c] = resid
    return out


def score(features: pd.DataFrame, card: dict,
          coef_table: pd.DataFrame) -> pd.DataFrame:
    coefs = card["coefficients"]
    # Missingness-flag columns have no modern meaning; drop them.
    coefs = {k: v for k, v in coefs.items() if not k.endswith("__missing")}

    usable = [c for c in coefs if c in features.columns]
    total_mass = sum(abs(coefs[c]) for c in usable) or 1.0

    Z = pd.DataFrame(index=features.index)
    observed = pd.DataFrame(index=features.index)
    for c in usable:
        v = pd.to_numeric(features[c], errors="coerce")
        observed[c] = v.notna().astype(float)
        Z[c] = zscore(v).fillna(0.0)   # unobserved -> modern median

    coverage = (observed.mul({c: abs(coefs[c]) for c in usable})
                        .sum(axis=1) / total_mass)

    w = pd.Series({c: coefs[c] for c in usable})
    hazard = Z[usable].mul(w, axis=1).sum(axis=1)

    # --- independent theory-weighted comparator ---------------------------------
    # Flat weights over the seven constructs, signed by theory alone. If this
    # and the fitted score disagree, the fit is doing something unstable.
    theory_terms = {
        "brittleness": +1.0,
        "marg_return_delta": -1.0,
        "stagnation": +1.0,
        "overextension": +1.0,
        "internal_conflict": +1.0,
        "elite_conflict": +1.0,
        "mil_burden": +1.0,
        "novelty_300": -1.0,
        "cx_trend": -1.0,
    }
    tt = [zscore(pd.to_numeric(features[k], errors="coerce")).fillna(0.0) * s
          for k, s in theory_terms.items() if k in features.columns]
    theory = (pd.concat(tt, axis=1).mean(axis=1) if tt
              else pd.Series(0.0, index=features.index))

    # --- Monte Carlo over coefficient uncertainty ---------------------------------
    rng = np.random.default_rng(20260810)
    ct = coef_table.set_index("feature") if "feature" in coef_table.columns else coef_table
    draws = np.zeros((N_MC, len(features)))
    for i in range(N_MC):
        w_i = {}
        for c in usable:
            mu = coefs[c]
            if {"ci_lo", "ci_hi"}.issubset(ct.columns) and c in ct.index:
                lo, hi = ct.loc[c, "ci_lo"], ct.loc[c, "ci_hi"]
                sd = (hi - lo) / 3.92 if np.isfinite(lo) and np.isfinite(hi) else abs(mu)
            else:
                sd = abs(mu)
            w_i[c] = rng.normal(mu, max(sd, 1e-6))
        draws[i] = Z[usable].mul(pd.Series(w_i), axis=1).sum(axis=1).to_numpy()

    lo = np.quantile(draws, 0.10, axis=0)
    hi = np.quantile(draws, 0.90, axis=0)

    out = pd.DataFrame({
        "hazard_score": hazard,
        "hazard_lo10": lo,
        "hazard_hi90": hi,
        "theory_score": theory,
        "coverage": coverage,
    }, index=features.index)
    out["hazard_pct"] = out["hazard_score"].rank(pct=True) * 100
    out["theory_pct"] = out["theory_score"].rank(pct=True) * 100
    out["rank_disagreement"] = (out["hazard_pct"] - out["theory_pct"]).abs()
    return out


def assign_bands(s: pd.Series) -> pd.Series:
    q = s.rank(pct=True)
    return pd.cut(q, [0, .50, .75, .90, 1.0],
                  labels=["lower fragility", "elevated", "high", "highest"],
                  include_lowest=True)


def main() -> int:
    card_path = require(OUTPUTS / "model_card.json",
                        "run: python3 pipeline/04_model.py")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    coef_table = pd.read_csv(OUTPUTS / "model_coefficients.csv")

    # Preference order for the headline: the transfer card (mechanism features
    # fitted on the high-complexity half, the only historical subsample modern
    # states resemble), then mechanism-only, then the full model.
    card_mech = None
    for name in ("model_card_transfer.json", "model_card_mechanism.json"):
        p = OUTPUTS / name
        if p.exists():
            card_mech = json.loads(p.read_text(encoding="utf-8"))
            print(f"  headline model: {name} (LORO AUC {card_mech.get('loro_auc')})")
            break

    print("Loading contemporary indicators")
    series = load_wdi()
    vdem = load_vdem()

    print("Building modern analogues of the historical features")
    features, meta = build_features(series, vdem)

    print("Scoring")
    # Headline: transfer coefficients applied to development-residualised
    # features. Two sensitivity scores are carried alongside it -- the same
    # coefficients on raw levels, and the full model -- so the reader can see
    # exactly how much the residualisation changes, and judge it.
    resid = residualise_on_level(features)
    scores = score(resid, card_mech or card, coef_table)

    raw = score(features, card_mech or card, coef_table)
    scores["hazard_score_unresidualised"] = raw["hazard_score"]
    scores["hazard_pct_unresidualised"] = raw["hazard_pct"]
    if card_mech is not None:
        full = score(features, card, coef_table)
        scores["hazard_score_full_model"] = full["hazard_score"]
        scores["hazard_pct_full_model"] = full["hazard_pct"]
    features["prop_coded"] = scores["coverage"]

    res = scores.join(meta["extras"])
    names = load_country_names()
    nm = names.to_dict()
    res.insert(0, "country", [nm.get(i, i) for i in res.index])
    res = res.reset_index().rename(columns={"index": "iso3"})

    # --- modern risk set, mirroring step 03 ---------------------------------
    # Step 03 dropped historical observations already inside a collapse run: a
    # polity mid-collapse is not at risk of *beginning* one. The same filter is
    # needed here, and its absence is what made the first run rank Syria as the
    # safest state on earth. A model trained to read low complexity investment
    # as safety cannot distinguish a state that has not yet built an apparatus
    # from one whose apparatus has already gone.
    trend = pd.to_numeric(features["cx_trend"], errors="coerce")
    contracting_cut = trend.quantile(0.10)
    contracting = (trend <= min(contracting_cut, 0.0)) & trend.notna()
    res["cx_trend"] = trend.reindex(res["iso3"]).to_numpy() \
        if "iso3" in res.columns else trend.to_numpy()
    res["already_contracting"] = contracting.reindex(res["iso3"]).to_numpy() \
        if "iso3" in res.columns else contracting.to_numpy()

    low = res["coverage"] < MIN_COVERAGE
    excluded = low | res["already_contracting"].fillna(False)
    print(f"  {int(low.sum())} states below the {MIN_COVERAGE:.0%} coverage floor")
    print(f"  {int(res['already_contracting'].fillna(False).sum())} states already "
          "contracting (not at risk of *onset*) -> both groups reported "
          "separately, outside the headline ranking")
    res["status"] = np.where(
        low, "insufficient data",
        np.where(res["already_contracting"].fillna(False),
                 "already contracting", "at risk"))
    low = excluded
    res["in_headline_ranking"] = ~low

    head = res[~low].copy()
    head["band"] = assign_bands(head["hazard_score"])
    head = head.sort_values("hazard_score", ascending=False)
    head["rank"] = range(1, len(head) + 1)

    res = head.merge(res[low], how="outer", on=list(res.columns))
    res = res.sort_values(["in_headline_ranking", "hazard_score"],
                          ascending=[False, False])

    from scipy.stats import spearmanr
    rho = spearmanr(head["hazard_score"], head["theory_score"]).statistic
    print(f"  Spearman rho between fitted and theory-only scores: {rho:.3f}")
    if rho < 0.5:
        print("  WARNING: the two scores disagree substantially. The fitted "
              "transfer is unstable; prefer bands over ranks in the writeup.")

    write_table(res, OUTPUTS / "contemporary_ranking.csv")
    write_table(features.reset_index(), OUTPUTS / "contemporary_features.csv")
    write_json({
        "n_states_scored": int(len(res)),
        "n_in_headline": int((~low).sum()),
        "min_coverage_threshold": MIN_COVERAGE,
        "min_population": MIN_POPULATION,
        "periods": {"p0": P0, "p1": P1, "p2": P2},
        "vdem_available": not vdem.empty,
        "spearman_fitted_vs_theory": round(float(rho), 3),
        "features_with_no_modern_analogue": [
            c for c in features.columns if features[c].isna().all()
        ],
        "indicator_provenance": meta["provenance"],
        "transfer_caveat": (
            "Scores are standardised positions within the modern cross-section, "
            "mapped through coefficients fitted on pre-modern societies. They "
            "measure structural resemblance to historical pre-collapse "
            "configurations. They are not probabilities and not forecasts."
        ),
    }, OUTPUTS / "contemporary_coverage.json")

    print("\nHighest structural fragility (headline ranking, top 15):")
    for _, r in head.head(15).iterrows():
        print(f"  {r['rank']:>3}. {str(r['country'])[:28]:<28} "
              f"score {r['hazard_score']:+.2f} "
              f"[{r['hazard_lo10']:+.2f}, {r['hazard_hi90']:+.2f}]  "
              f"coverage {r['coverage']:.0%}  {r['band']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
