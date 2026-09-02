#!/usr/bin/env python3
"""
Step 08 — a second outcome that is not defined in terms of complexity.

Everything wrong with steps 02–07 has one root: collapse was defined as loss of
complexity, so the best predictor of it was complexity, and the synthetic null
showed that ~79% of the apparent skill followed from that coupling alone. No
mechanism can be tested fairly against an outcome it is entangled with.

CrisisDB breaks the entanglement. Its 169 episodes are coded by historians on
consequences that have nothing to do with the Seshat complexity index:

    fragmentation   the polity breaks into pieces
    downw.mob       elites lose their position
    extermination   mass killing
    Severity        an ordinal 0–7 summary

Two outcomes are built from these, deliberately excluding `uprising` and
`civil.war` — the feature set contains lagged internal conflict, so predicting
those would mostly be measuring autocorrelation and would look like a success.

    frag_or_elite   fragmentation or elite downward mobility (the broad one)
    severe          Severity >= 5 (the strict one)

Three things this step must get right to be honest:

1. **`.inf` values are data.** CrisisDB writes `1.inf` for "inferred present".
   The step-02 parser coerced those to NaN and quietly threw away 15–30 codings
   per column. They are read here as present, with the inference rate reported.
2. **Absence of a coded crisis is not absence of crisis.** CrisisDB is not
   exhaustive. The risk set is therefore restricted to the window each region's
   coded cases actually span, so a zero means "no crisis coded in a period the
   coders were looking at" rather than "nobody looked".
3. **The same null applies.** Level dominance and the synthetic-null logic are
   re-run against this outcome, because a new outcome deserves the same scepticism
   the first one eventually got.

Outputs
    outputs/crisis_outcome_labels.csv
    outputs/crisis_model_comparison.csv
    outputs/crisis_outcome_results.json
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    CRISIS_CSV, HORIZON, INTERIM, OUTPUTS, PROCESSED, STEP, require,
    write_json, write_table,
)
from sklearn.metrics import roc_auc_score  # noqa: E402


def _load(stem: str):
    spec = importlib.util.spec_from_file_location(stem, HERE / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODEL = _load("04_model")

ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7,
         "viii": 8, "ix": 9, "x": 10, "xi": 11, "xii": 12, "xiii": 13,
         "xiv": 14, "xv": 15, "xvi": 16, "xvii": 17, "xviii": 18, "xix": 19,
         "xx": 20, "xxi": 21}

CONSEQUENCES = ["decline", "collapse", "epidemic", "downw.mob", "extermination",
                "uprising", "civil.war", "century.plus", "fragmentation",
                "capital", "conquest", "assassin", "depose"]

# Margin around a region's coded crisis span within which a zero is trusted.
COVERAGE_MARGIN = 300


def parse_code(s) -> tuple[float, bool]:
    """CrisisDB codes -> (value, was_inferred). 'U.susp'/blank -> (nan, False)."""
    if pd.isna(s):
        return np.nan, False
    t = str(s).strip().lower()
    inferred = t.endswith(".inf")
    if inferred:
        t = t[:-4]
    if t in ("0", "1"):
        return float(t), inferred
    return np.nan, False


def parse_period(text, fallback: tuple[float, float]) -> tuple[float, float]:
    """'II c bce' -> (-200, -101); 'X-XII c' -> (900, 1199); else the polity span."""
    if pd.isna(text):
        return fallback
    t = str(text).strip().lower().replace("–", "-").replace("—", "-")
    bce = "bce" in t or "bc" in t
    t = re.sub(r"\b(bce|bc|ce|ad)\b", " ", t)
    t = t.replace(" c ", " ").replace(" c", " ").strip(" -")
    nums = [ROMAN[m] for m in re.findall(r"[ivxl]+", t) if m in ROMAN]
    if not nums:
        return fallback
    lo_c, hi_c = min(nums), max(nums)
    if bce:
        # 2nd century BCE spans -200 .. -101
        return float(-100 * hi_c), float(-100 * lo_c + 99)
    return float(100 * (lo_c - 1)), float(100 * hi_c - 1)


def build_crisis_labels(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    for enc in ("utf-8", "latin-1"):
        try:
            cdb = pd.read_csv(require(CRISIS_CSV), encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    cdb.columns = [str(c).strip() for c in cdb.columns]

    stats = {}
    for k in CONSEQUENCES:
        if k not in cdb.columns:
            continue
        parsed = cdb[k].map(parse_code)
        cdb[k + "_v"] = [p[0] for p in parsed]
        inf = sum(p[1] for p in parsed)
        stats[k] = {"present": int(np.nansum(cdb[k + "_v"])),
                    "inferred": int(inf),
                    "unknown": int(cdb[k + "_v"].isna().sum())}
    cdb["severity_v"] = pd.to_numeric(cdb.get("Severity"), errors="coerce")

    matches = pd.read_csv(require(OUTPUTS / "crisisdb_matches.csv",
                                  "run: python3 pipeline/02_labels.py"))
    cdb = cdb.reset_index(drop=True)
    matches = matches.reset_index(drop=True)
    cdb["NGA"] = matches["matched_NGA"]
    cdb["ok"] = matches["matched"] & matches["matched_NGA"].notna()

    span = []
    for _, r in cdb.iterrows():
        fb = (r.get("Polity.Date.From", np.nan), r.get("Polity.Date.To", np.nan))
        fb = (float(fb[0]) if pd.notna(fb[0]) else -10000,
              float(fb[1]) if pd.notna(fb[1]) else 2000)
        span.append(parse_period(r.get("Crisis.Period"), fb))
    cdb["yr_from"] = [s[0] for s in span]
    cdb["yr_to"] = [s[1] for s in span]
    cdb["period_parsed"] = cdb["Crisis.Period"].notna()

    # Two outcomes, both independent of the complexity index.
    frag = cdb.get("fragmentation_v", pd.Series(np.nan, index=cdb.index)).fillna(0)
    elite = cdb.get("downw.mob_v", pd.Series(np.nan, index=cdb.index)).fillna(0)
    exterm = cdb.get("extermination_v", pd.Series(np.nan, index=cdb.index)).fillna(0)
    cdb["y_frag_or_elite"] = ((frag + elite + exterm) > 0).astype(int)
    cdb["y_severe"] = (cdb["severity_v"] >= 5).astype(int)

    use = cdb[cdb["ok"]].copy()
    stats["cases_total"] = int(len(cdb))
    stats["cases_matched"] = int(len(use))
    stats["periods_parsed"] = int(use["period_parsed"].sum())
    stats["n_frag_or_elite"] = int(use["y_frag_or_elite"].sum())
    stats["n_severe"] = int(use["y_severe"].sum())
    stats["ngas_covered"] = int(use["NGA"].nunique())

    # Coverage window per region: a zero only counts where the coders looked.
    cover = use.groupby("NGA").agg(lo=("yr_from", "min"), hi=("yr_to", "max"))

    lab = panel[["NGA", "Time"]].copy()
    for outcome in ("y_frag_or_elite", "y_severe"):
        onset = np.zeros(len(lab), dtype=int)
        for _, cr in use[use[outcome] == 1].iterrows():
            m = ((lab["NGA"] == cr["NGA"])
                 & (lab["Time"] >= np.floor(cr["yr_from"] / STEP) * STEP)
                 & (lab["Time"] <= np.ceil(cr["yr_to"] / STEP) * STEP))
            idx = lab.index[m]
            if len(idx):
                onset[lab.index.get_loc(idx[0])] = 1   # first century only
        lab[outcome] = onset

    lab["in_coverage"] = False
    for nga, row in cover.iterrows():
        m = ((lab["NGA"] == nga)
             & (lab["Time"] >= row["lo"] - COVERAGE_MARGIN)
             & (lab["Time"] <= row["hi"] + COVERAGE_MARGIN))
        lab.loc[m, "in_coverage"] = True
    stats["region_centuries_in_coverage"] = int(lab["in_coverage"].sum())
    return lab, stats


def horizon_outcome(f: pd.DataFrame, lab: pd.DataFrame, col: str) -> pd.DataFrame:
    """y = 1 if an onset of `col` falls in (t, t+HORIZON]."""
    steps = HORIZON // STEP
    out = []
    for nga, g in lab.sort_values(["NGA", "Time"]).groupby("NGA"):
        g = g.reset_index(drop=True)
        v = g[col].to_numpy()
        y = np.zeros(len(g), dtype=int)
        for i in range(len(g)):
            fut = v[i + 1: i + 1 + steps]
            y[i] = int(fut.sum() > 0)
        out.append(g[["NGA", "Time", "in_coverage"]].assign(**{f"y_{col}": y}))
    o = pd.concat(out, ignore_index=True)
    return f.merge(o, on=["NGA", "Time"], how="inner")


def evaluate(df: pd.DataFrame, feats: list[str], doc: pd.DataFrame,
             label: str) -> list[dict]:
    rows = []
    fam = doc.set_index("feature")["family"].to_dict()
    mech = [c for c in feats
            if not fam.get(c, "").startswith(("1 level", "7 control"))]
    specs = {
        "full (all features)": feats,
        "complexity level alone": ["cx_level"],
        "mechanism only": mech,
        "mechanism only, level-residualised": mech,
    }
    for name, cols in specs.items():
        cols = [c for c in cols if c in df.columns]
        d = df
        if "residualised" in name:
            d = MODEL.residualise_on_level(df, cols)
        cv = MODEL.leave_one_group_out(d, cols, "NGA")
        if not len(cv) or cv["y"].nunique() < 2:
            continue
        rows.append({
            "outcome": label, "model": name, "n_features": len(cols),
            "n": int(len(d)), "events": int(d["y"].sum()),
            "base_rate": round(float(d["y"].mean()), 4),
            "auc": round(float(roc_auc_score(cv["y"], cv["p"])), 4),
        })
    return rows


def permutation_p(df: pd.DataFrame, feats: list[str], observed: float,
                  n: int = 60) -> float:
    rng = np.random.default_rng(4242)
    hits = 0
    for _ in range(n):
        d = df.copy()
        d["y"] = d.groupby("NGA")["y"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        if d["y"].nunique() < 2:
            continue
        cv = MODEL.leave_one_group_out(d, feats, "NGA")
        if len(cv) and cv["y"].nunique() > 1:
            hits += roc_auc_score(cv["y"], cv["p"]) >= observed
    return round(hits / n, 4)


def main() -> int:
    panel = pd.read_csv(require(INTERIM / "panel.csv"))
    feat = pd.read_csv(require(PROCESSED / "features.csv"))
    doc = pd.read_csv(OUTPUTS / "feature_dictionary.csv")
    feats = [f for f in doc["feature"] if f in feat.columns]

    print("Building CrisisDB outcomes")
    lab, stats = build_crisis_labels(panel)
    print(f"  {stats['cases_matched']}/{stats['cases_total']} cases matched, "
          f"{stats['ngas_covered']} regions, "
          f"{stats['periods_parsed']} crisis periods parsed")
    print(f"  fragmentation/elite/extermination cases: {stats['n_frag_or_elite']}; "
          f"severity>=5: {stats['n_severe']}")
    inf_total = sum(v["inferred"] for k, v in stats.items()
                    if isinstance(v, dict) and "inferred" in v)
    print(f"  '.inf' codings recovered that step 02 discarded: {inf_total}")
    write_table(lab, OUTPUTS / "crisis_outcome_labels.csv")

    results, all_rows = {}, []
    for col, label in [("y_frag_or_elite", "fragmentation / elite collapse"),
                       ("y_severe", "severity >= 5")]:
        d = horizon_outcome(feat.drop(columns=["y"]), lab, col)
        d = d[d["in_coverage"]].copy()
        d["y"] = d[f"y_{col}"]
        if d["y"].sum() < 10 or d["NGA"].nunique() < 5:
            print(f"\n{label}: too few events ({int(d['y'].sum())}) — skipped")
            continue
        print(f"\n{label}: {len(d)} region-centuries in CrisisDB coverage, "
              f"{int(d['y'].sum())} events ({d['y'].mean():.1%}), "
              f"{d['NGA'].nunique()} regions")
        rows = evaluate(d, feats, doc, label)
        for r in rows:
            print(f"    {r['model']:<38} {r['n_features']:>2}f  AUC {r['auc']}")
        all_rows += rows
        best = max((r for r in rows if "residualised" in r["model"]),
                   key=lambda r: r["auc"], default=None)
        if best:
            p = permutation_p(d, [c for c in feats
                                  if not doc.set_index('feature')['family']
                                  .get(c, '').startswith(('1 level', '7 control'))],
                              best["auc"])
            print(f"    permutation p for the residualised model: {p}")
            results[label] = {"rows": rows, "permutation_p_residualised": p}

    comp = pd.DataFrame(all_rows)
    if len(comp):
        write_table(comp, OUTPUTS / "crisis_model_comparison.csv")
    write_json({"crisisdb_stats": stats, "results": results,
                "coverage_margin_years": COVERAGE_MARGIN,
                "excluded_outcomes": ["uprising", "civil.war"],
                "exclusion_reason": "the feature set contains lagged internal "
                                    "conflict; predicting these would largely "
                                    "measure autocorrelation"},
               OUTPUTS / "crisis_outcome_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
