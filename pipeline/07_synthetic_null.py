#!/usr/bin/env python3
"""
Step 07 — is the complexity-level effect a finding or arithmetic?

The headline historical result is that complexity level alone predicts collapse
at AUC ~0.855, beating all 25 engineered features. There is an obvious deflationary
explanation: collapse is *defined* as a large fall in complexity, and only a
complex society has complexity to lose. If that is the whole story, the number
says nothing about Tainter and everything about the definition.

The way to settle it is to feed the pipeline data that contains no mechanism at
all and see what it reports. Three nulls, in increasing order of how much of the
real data's texture they preserve:

  iid            complexity is a random walk with constant step variance
  bootstrap      steps resampled from the pooled distribution of real steps,
                 preserving their marginal distribution and fat tails
  level_cond     steps resampled from real steps observed at a *similar
                 complexity level*, so big societies swing as widely as they
                 really do — but the swing still depends on nothing except size

`level_cond` is the one that matters. It reproduces the heteroscedasticity that
could manufacture the level effect, while containing no declining returns, no
brittleness, no adaptive failure — nothing. Whatever AUC it yields is the floor
below which the real result means nothing.

Series start from each region's true initial value, keep the real time grid and
missingness, and are clipped to the observed complexity range.

Usage
    python3 pipeline/07_synthetic_null.py --null level_cond --draws 40
    python3 pipeline/07_synthetic_null.py --summary

Outputs
    outputs/synthetic_null_draws.csv     one row per draw (appended across runs)
    outputs/synthetic_null_summary.csv   null distributions vs the observed value
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HORIZON, INTERIM, OUTPUTS, STEP, WINDOW, require, write_table  # noqa: E402

from sklearn.metrics import roc_auc_score  # noqa: E402


def _load(stem: str):
    spec = importlib.util.spec_from_file_location(stem, HERE / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LAB = _load("02_labels")
FEAT = _load("03_features")
MODEL = _load("04_model")

DRAWS_CSV = OUTPUTS / "synthetic_null_draws.csv"
N_LEVEL_BINS = 5


def real_increments(panel: pd.DataFrame) -> pd.DataFrame:
    """Observed one-step changes in complexity, tagged by the level they began at."""
    rows = []
    for _, g in panel.sort_values(["NGA", "Time"]).groupby("NGA"):
        c = g["C"].to_numpy(dtype=float)
        for i in range(len(c) - 1):
            if np.isfinite(c[i]) and np.isfinite(c[i + 1]):
                rows.append((c[i], c[i + 1] - c[i]))
    return pd.DataFrame(rows, columns=["level", "step"])


def simulate_C(panel: pd.DataFrame, inc: pd.DataFrame, null: str,
               rng: np.random.Generator) -> pd.Series:
    lo, hi = panel["C"].min(), panel["C"].max()
    sd = inc["step"].std(ddof=0)

    if null == "level_cond":
        edges = np.quantile(inc["level"], np.linspace(0, 1, N_LEVEL_BINS + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        bins = {b: inc.loc[np.digitize(inc["level"], edges[1:-1]) == b,
                           "step"].to_numpy()
                for b in range(N_LEVEL_BINS)}

    out = pd.Series(np.nan, index=panel.index, dtype=float)
    for nga, g in panel.groupby("NGA", sort=True):
        g = g.sort_values("Time")
        c = g["C"].to_numpy(dtype=float)
        sim = np.full(len(c), np.nan)
        # Start where the region really started, so the level range is honest.
        first = next((i for i, v in enumerate(c) if np.isfinite(v)), None)
        if first is None:
            continue
        sim[first] = c[first]
        for i in range(first + 1, len(c)):
            if not np.isfinite(c[i]):
                continue          # preserve the real gaps
            prev = sim[i - 1] if np.isfinite(sim[i - 1]) else sim[first]
            if null == "iid":
                step = rng.normal(0.0, sd)
            elif null == "bootstrap":
                step = rng.choice(inc["step"].to_numpy())
            else:
                b = int(np.digitize([prev], edges[1:-1])[0])
                pool = bins.get(b)
                step = rng.choice(pool) if pool is not None and len(pool) \
                    else rng.normal(0.0, sd)
            sim[i] = float(np.clip(prev + step, lo, hi))
        out.loc[g.index] = sim
    return out


def one_draw(panel: pd.DataFrame, inc: pd.DataFrame, null: str,
             feats_doc: pd.DataFrame, rng: np.random.Generator) -> dict | None:
    sim = panel.copy()
    sim["C"] = simulate_C(panel, inc, null, rng)

    labels = LAB.label_collapses(sim, LAB.THETA_DEFAULT)
    sim = sim.merge(labels[["NGA", "Time", "collapse_onset", "in_collapse_run"]],
                    on=["NGA", "Time"], how="left")

    f = FEAT.engineer(sim)
    f = f.merge(labels[["NGA", "Time", "collapse_onset", "in_collapse_run"]],
                on=["NGA", "Time"], how="left")
    f = f.rename(columns={"collapse_onset": "y"})
    f["y"] = f["y"].fillna(False).astype(int)

    f = f[~(f["in_collapse_run"].fillna(False) & (f["y"] == 0))]
    keep = [g[g["Time"] <= g["Time"].max() - HORIZON] for _, g in f.groupby("NGA")]
    f = pd.concat(keep, ignore_index=True)
    core = ["cx_trend", "marg_return", "saturation"]
    f = f[f[core].notna().all(axis=1)]
    if f["y"].sum() < 8 or f["NGA"].nunique() < 5:
        return None

    feats = [c for c in feats_doc["feature"] if c in f.columns]
    res = {"null": null, "n": len(f), "events": int(f["y"].sum()),
           "base_rate": round(float(f["y"].mean()), 4)}

    cv = MODEL.leave_one_group_out(f, ["cx_level"], "NGA")
    res["auc_level_only"] = (round(float(roc_auc_score(cv["y"], cv["p"])), 4)
                             if len(cv) and cv["y"].nunique() > 1 else None)
    cv = MODEL.leave_one_group_out(f, feats, "NGA")
    res["auc_full"] = (round(float(roc_auc_score(cv["y"], cv["p"])), 4)
                       if len(cv) and cv["y"].nunique() > 1 else None)

    # Event rate in the top complexity decile — the real data shows 20.9%.
    try:
        d = pd.qcut(f["cx_level"], 10, labels=False, duplicates="drop")
        res["top_decile_rate"] = round(
            float(f.loc[d == d.max(), "y"].mean()) * 100, 2)
    except Exception:
        res["top_decile_rate"] = None
    return res


def summarise() -> int:
    require(DRAWS_CSV, "run the nulls first, e.g. --null level_cond --draws 40")
    d = pd.read_csv(DRAWS_CSV)
    obs = pd.read_csv(OUTPUTS / "nested_model_comparison.csv")
    obs_level = float(obs.loc[obs.model == "complexity level alone", "auc"].iloc[0])
    obs_full = float(obs.loc[obs.model == "full (all 25)", "auc"].iloc[0])

    rows = []
    for null, g in d.groupby("null"):
        for metric, observed in [("auc_level_only", obs_level),
                                 ("auc_full", obs_full)]:
            v = g[metric].dropna()
            if not len(v):
                continue
            rows.append({
                "null": null, "metric": metric, "draws": len(v),
                "null_mean": round(float(v.mean()), 4),
                "null_p95": round(float(np.quantile(v, 0.95)), 4),
                "null_max": round(float(v.max()), 4),
                "observed": round(observed, 4),
                "p_value": round(float((v >= observed).mean()), 4),
                "observed_exceeds_null_p95": bool(observed > np.quantile(v, 0.95)),
            })
        v = g["top_decile_rate"].dropna()
        if len(v):
            rows.append({
                "null": null, "metric": "top_decile_event_rate_pct",
                "draws": len(v), "null_mean": round(float(v.mean()), 2),
                "null_p95": round(float(np.quantile(v, 0.95)), 2),
                "null_max": round(float(v.max()), 2),
                "observed": 20.9, "p_value": round(float((v >= 20.9).mean()), 4),
                "observed_exceeds_null_p95": bool(20.9 > np.quantile(v, 0.95)),
            })
    out = pd.DataFrame(rows)
    write_table(out, OUTPUTS / "synthetic_null_summary.csv")
    print()
    print(out.to_string(index=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--null", choices=["iid", "bootstrap", "level_cond"])
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20260810)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.summary:
        return summarise()
    if not args.null:
        raise SystemExit("choose --null {iid,bootstrap,level_cond} or --summary")

    panel = pd.read_csv(require(INTERIM / "panel.csv",
                                "run: python3 pipeline/01_build_panel.py"))
    panel["C"] = LAB.complexity_series(panel)
    doc = pd.read_csv(OUTPUTS / "feature_dictionary.csv")
    inc = real_increments(panel)
    print(f"{len(inc):,} real one-step increments; sd {inc['step'].std(ddof=0):.3f}")

    rng = np.random.default_rng(args.seed + abs(hash(args.null)) % 10_000)
    rows = []
    for i in range(args.draws):
        r = one_draw(panel, inc, args.null, doc, rng)
        if r:
            rows.append(r)
            if (i + 1) % 5 == 0:
                v = pd.DataFrame(rows)["auc_level_only"].dropna()
                print(f"  {i+1}/{args.draws}  level-only AUC so far: "
                      f"mean {v.mean():.3f}, max {v.max():.3f}")
    if not rows:
        print("  every draw produced too few events to score")
        return 1

    new = pd.DataFrame(rows)
    if DRAWS_CSV.exists():
        new = pd.concat([pd.read_csv(DRAWS_CSV), new], ignore_index=True)
    write_table(new, DRAWS_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
