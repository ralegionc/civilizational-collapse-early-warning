#!/usr/bin/env python3
"""
Step 03 — engineer the Tainter/Turchin leading indicators.

Everything here is computed from a trailing window ending at time t and is used
to predict a collapse onset in (t, t+HORIZON]. No feature may touch data at or
after the outcome window; that constraint is enforced by construction (only
negative lags are ever indexed) and re-checked at the end.

Feature families, and the argument each one encodes:

  1. LEVEL        How complex is it, and how fast was it still growing?
  2. MARGINAL     Tainter's core claim. Benefit per additional unit of
     RETURNS      complexity investment, and crucially the *change* in that
                  ratio -- declining marginal returns, not low returns.
  3. BRITTLENESS  Over-optimisation. Every subsystem pushed near its ceiling
                  with no dispersion left between them means no slack to
                  reallocate when a shock lands.
  4. ADAPTIVE     Stagnation at a high level, and the absence of any new
     CAPACITY     institutional adoption over three centuries.
  5. OVEREXTENSION Territory outrunning the information and transport
                  infrastructure that has to administer it.
  6. STRESS       Internal conflict, intra-elite conflict, military burden --
                  lagged, so they are precursors and not the collapse itself.
  7. CONTROLS     Polity age, and Seshat's own coding density, because coding
                  effort is not uniform across time and region and would
                  otherwise be mistaken for signal.

Outputs
    data/processed/features.csv   modelling matrix (risk set only)
    outputs/feature_dictionary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BENEFIT_VARS, EXTERNAL_CONFLICT_VARS, HORIZON, INTERIM, INTERNAL_CONFLICT_VARS,
    INVESTMENT_VARS, OUTPUTS, PROCESSED, STEP, WINDOW, minmax, require,
    safe_ratio, write_table, zscore,
)

LAGS = WINDOW // STEP  # 3 steps of 100 years

# Institutions whose first appearance marks genuine adaptive innovation.
NOVELTY_VARS = [
    "FullTBur", "ExamSyst", "MeritProm", "Judge", "Lawyer", "LegCode",
    "Irrigation", "WaterSuppl", "Market", "FoodStor", "Road", "Bridge",
    "Canal", "Port", "Courier", "PostService",
    "Script", "Calendar", "History", "Philosophy", "SciLit", "Article",
    "Token", "PrecMetal", "IndigCoin", "PaperCurr",
]

FEATURE_DOC: list[tuple[str, str, str]] = [
    ("cx_level", "1 level", "Complexity index C at time t"),
    ("cx_trend", "1 level", "Mean change in C per century over the trailing 300y"),
    ("cx_accel", "1 level", "Change in cx_trend vs the previous 300y window"),
    ("avg_return", "2 marginal returns", "Benefit index / investment index at t"),
    ("marg_return", "2 marginal returns", "delta-benefit / delta-investment over trailing 300y"),
    ("marg_return_delta", "2 marginal returns",
     "Change in marginal return vs the previous window - Tainter's declining-returns signal"),
    ("invest_growth", "2 marginal returns", "Change in the investment index over 300y"),
    ("benefit_growth", "2 marginal returns", "Change in the benefit index over 300y"),
    ("saturation", "3 brittleness", "Mean proximity of complexity subsystems to their historical ceiling"),
    ("slack", "3 brittleness", "Dispersion across complexity subsystems; low = over-optimised"),
    ("brittleness", "3 brittleness", "saturation x (1 - slack): everything maxed and nothing spare"),
    ("stagnation", "4 adaptive capacity", "High complexity with near-zero change over 300y"),
    ("novelty_300", "4 adaptive capacity", "Count of institutions newly adopted in the trailing 300y"),
    ("novelty_drought", "4 adaptive capacity", "1 if no new institution in 300y while above median complexity"),
    ("overextension", "5 overextension", "z(Terr) - z(Info) - z(Infra): territory outrunning administration"),
    ("terr_growth", "5 overextension", "Territorial expansion over the trailing 300y"),
    ("mil_burden", "6 stress", "log10 army size minus log10 population"),
    ("miltech_rel", "6 stress", "z(MilTech) - z(Pop): military investment relative to demographic base"),
    ("internal_conflict", "6 stress", "Trailing-window mean of internal war / uprising / revolt / rebellion"),
    ("elite_conflict", "6 stress", "Trailing-window mean of intra-elite conflict"),
    ("external_conflict", "6 stress", "Trailing-window mean of external and frontier war"),
    ("conflict_trend", "6 stress", "Change in internal conflict vs the previous window"),
    ("agri_trend", "6 stress", "Change in agricultural productivity over 300y"),
    ("polity_age", "7 control", "Years since the current polity began"),
    ("prop_coded", "7 control", "Seshat coding density for the observation"),
]

MODEL_FEATURES = [f for f, _, _ in FEATURE_DOC]


def lagged(g: pd.DataFrame, col: str, k: int) -> pd.Series:
    """Value of `col` k steps earlier, NaN if the NGA history is too short.

    Uses positional shift, which is safe because 01_build_panel enforces a
    strict 100-year grid with one row per (NGA, Time).
    """
    return g[col].shift(k)


def build_indices(panel: pd.DataFrame) -> pd.DataFrame:
    """Investment and benefit indices, each on a common 0-1 scale."""
    inv_have = [c for c in INVESTMENT_VARS if c in panel.columns]
    ben_have = [c for c in BENEFIT_VARS if c in panel.columns]
    if len(inv_have) < 3 or len(ben_have) < 2:
        raise SystemExit(
            f"not enough complexity variables present "
            f"(investment={inv_have}, benefit={ben_have})"
        )

    inv_scaled = pd.concat({c: minmax(panel[c]) for c in inv_have}, axis=1)
    ben_scaled = pd.concat({c: minmax(panel[c]) for c in ben_have}, axis=1)

    panel = panel.copy()
    panel["I"] = inv_scaled.mean(axis=1)
    panel["B"] = ben_scaled.mean(axis=1)
    # Dispersion across subsystems: how much room is left anywhere in the system.
    panel["_sat"] = inv_scaled.mean(axis=1)
    panel["_slack"] = inv_scaled.std(axis=1, ddof=0)
    return panel


def novelty_count(g: pd.DataFrame, cols: list[str], k: int) -> pd.Series:
    """How many institutions crossed from absent to present in the last k steps."""
    if not cols:
        return pd.Series(np.nan, index=g.index)
    present = (g[cols] > 0.5).astype(float)
    prior = present.shift(k)
    newly = ((present == 1) & (prior == 0)).sum(axis=1).astype(float)
    # Undefined where we do not have k steps of history.
    newly[prior.isna().all(axis=1)] = np.nan
    return newly


def window_mean(g: pd.DataFrame, cols: list[str], k: int) -> pd.Series:
    if not cols:
        return pd.Series(np.nan, index=g.index)
    row = g[cols].mean(axis=1)
    return row.rolling(k, min_periods=max(1, k - 1)).mean()


def engineer(panel: pd.DataFrame) -> pd.DataFrame:
    panel = build_indices(panel)

    internal = [c for c in INTERNAL_CONFLICT_VARS if c in panel.columns
                and c != "IntraElitW"]
    external = [c for c in EXTERNAL_CONFLICT_VARS if c in panel.columns]
    novelty_cols = [c for c in NOVELTY_VARS if c in panel.columns]

    # Global z-scores for the overextension contrast (cross-sectional meaning).
    for c in ("Terr", "Info", "Infra", "MilTech", "Pop"):
        if c in panel.columns:
            panel[f"z_{c}"] = zscore(panel[c])

    cx_median = panel["C"].median()

    out = []
    for nga, g in panel.groupby("NGA", sort=True):
        g = g.sort_values("Time").reset_index(drop=True)
        f = g[["NGA", "PolID", "Time"]].copy()

        # --- 1. level ------------------------------------------------------
        f["cx_level"] = g["C"]
        prev_c = lagged(g, "C", LAGS)
        prev2_c = lagged(g, "C", 2 * LAGS)
        f["cx_trend"] = (g["C"] - prev_c) / LAGS
        f["cx_accel"] = f["cx_trend"] - (prev_c - prev2_c) / LAGS

        # --- 2. marginal returns -------------------------------------------
        dI = g["I"] - lagged(g, "I", LAGS)
        dB = g["B"] - lagged(g, "B", LAGS)
        dI_prev = lagged(g, "I", LAGS) - lagged(g, "I", 2 * LAGS)
        dB_prev = lagged(g, "B", LAGS) - lagged(g, "B", 2 * LAGS)

        f["avg_return"] = safe_ratio(g["B"], g["I"], floor=0.05)
        mr = safe_ratio(dB, dI)
        mr_prev = safe_ratio(dB_prev, dI_prev)
        # Marginal return is heavy-tailed by construction; compress it so a
        # couple of near-zero denominators cannot dominate the fit.
        f["marg_return"] = np.arcsinh(mr)
        f["marg_return_delta"] = np.arcsinh(mr) - np.arcsinh(mr_prev)
        f["invest_growth"] = dI
        f["benefit_growth"] = dB

        # --- 3. brittleness -------------------------------------------------
        f["saturation"] = g["_sat"]
        f["slack"] = g["_slack"]
        f["brittleness"] = g["_sat"] * (1.0 - minmax(g["_slack"]))

        # --- 4. adaptive capacity ------------------------------------------
        sd_c = panel["C"].std(ddof=0)
        f["stagnation"] = (
            ((g["C"] - prev_c).abs() < 0.25 * sd_c) & (g["C"] > cx_median)
        ).astype(float)
        f.loc[prev_c.isna(), "stagnation"] = np.nan
        f["novelty_300"] = novelty_count(g, novelty_cols, LAGS)
        f["novelty_drought"] = (
            (f["novelty_300"] == 0) & (g["C"] > cx_median)
        ).astype(float)
        f.loc[f["novelty_300"].isna(), "novelty_drought"] = np.nan

        # --- 5. overextension ------------------------------------------------
        zt = g.get("z_Terr", pd.Series(np.nan, index=g.index))
        zi = g.get("z_Info", pd.Series(np.nan, index=g.index))
        zf = g.get("z_Infra", pd.Series(np.nan, index=g.index))
        f["overextension"] = zt - 0.5 * (zi.fillna(0) + zf.fillna(0))
        f.loc[zt.isna(), "overextension"] = np.nan
        f["terr_growth"] = g["Terr"] - lagged(g, "Terr", LAGS) \
            if "Terr" in g.columns else np.nan

        # --- 6. stress -------------------------------------------------------
        if "ArmySize" in g.columns and "Pop" in g.columns:
            f["mil_burden"] = g["ArmySize"] - g["Pop"]
        else:
            f["mil_burden"] = np.nan
        f["miltech_rel"] = g.get("z_MilTech", np.nan) - g.get("z_Pop", np.nan)

        f["internal_conflict"] = window_mean(g, internal, LAGS)
        f["elite_conflict"] = (
            window_mean(g, ["IntraElitW"], LAGS)
            if "IntraElitW" in g.columns else np.nan
        )
        f["external_conflict"] = window_mean(g, external, LAGS)
        f["conflict_trend"] = f["internal_conflict"] - f["internal_conflict"].shift(LAGS)
        f["agri_trend"] = (g["Agri"] - lagged(g, "Agri", LAGS)
                           if "Agri" in g.columns else np.nan)

        # --- 7. controls ------------------------------------------------------
        f["polity_age"] = g.get("polity_age", np.nan)
        f["prop_coded"] = g.get("PropCoded", np.nan)

        out.append(f)

    return pd.concat(out, ignore_index=True)


def main() -> int:
    panel = pd.read_csv(require(PROCESSED.parent / "interim" / "panel.csv",
                                "run: python3 pipeline/01_build_panel.py"))
    labels = pd.read_csv(require(INTERIM / "labels.csv",
                                 "run: python3 pipeline/02_labels.py"))

    panel = panel.merge(
        labels[["NGA", "Time", "C", "collapse_onset", "in_collapse_run",
                "established"]],
        on=["NGA", "Time"], how="left",
    )

    print("Engineering features")
    feats = engineer(panel)
    feats = feats.merge(
        labels[["NGA", "Time", "collapse_onset", "in_collapse_run"]],
        on=["NGA", "Time"], how="left",
    )
    feats = feats.rename(columns={"collapse_onset": "y"})
    feats["y"] = feats["y"].fillna(False).astype(int)

    n_all = len(feats)

    # --- risk set ------------------------------------------------------------
    # A polity already mid-collapse is not at risk of *beginning* one.
    mid = feats["in_collapse_run"].fillna(False) & (feats["y"] == 0)
    feats = feats[~mid].copy()
    print(f"  dropped {int(mid.sum())} rows already inside a collapse run")

    # Right-censoring: the last HORIZON years of each NGA cannot be scored.
    keep = []
    for nga, g in feats.groupby("NGA"):
        tmax = g["Time"].max()
        keep.append(g[g["Time"] <= tmax - HORIZON])
    feats = pd.concat(keep, ignore_index=True)
    print(f"  dropped right-censored tail rows -> {len(feats):,} at risk")

    # Rows with no trailing history have undefined dynamics.
    core = ["cx_trend", "marg_return", "saturation"]
    before = len(feats)
    feats = feats[feats[core].notna().all(axis=1)].copy()
    print(f"  dropped {before - len(feats):,} rows lacking {WINDOW}y of history")

    # --- leakage check --------------------------------------------------------
    # Any feature perfectly separating the outcome is a bug, not a discovery.
    suspicious = []
    for c in MODEL_FEATURES:
        if c not in feats.columns:
            continue
        s = feats[[c, "y"]].dropna()
        if len(s) < 30 or s["y"].nunique() < 2:
            continue
        a = s.loc[s["y"] == 1, c]
        b = s.loc[s["y"] == 0, c]
        if len(a) and len(b) and (a.max() < b.min() or a.min() > b.max()):
            suspicious.append(c)
    if suspicious:
        print(f"  WARNING: perfectly separating feature(s) {suspicious} "
              "- inspect for leakage before trusting the model")

    print(f"\n  risk set: {len(feats):,} of {n_all:,} NGA-centuries, "
          f"{int(feats['y'].sum())} onsets "
          f"({100 * feats['y'].mean():.1f}% base rate), "
          f"{feats['NGA'].nunique()} NGAs")

    missing = feats[MODEL_FEATURES].isna().mean().sort_values(ascending=False)
    thin = missing[missing > 0.4]
    if len(thin):
        print(f"  features >40% missing (will be median-imputed with a flag): "
              f"{list(thin.index)}")

    write_table(feats, PROCESSED / "features.csv")
    write_table(
        pd.DataFrame(FEATURE_DOC, columns=["feature", "family", "description"])
        .assign(pct_missing=lambda d: d["feature"].map(
            lambda f: round(100 * missing.get(f, np.nan), 1))),
        OUTPUTS / "feature_dictionary.csv",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
