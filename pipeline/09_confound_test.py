#!/usr/bin/env python3
"""
Step 09 — is the one surviving finding real, or is it visibility?

Step 08 left exactly one positive result standing: complexity level predicts
crisis *severity* at AUC 0.732, against an outcome coded by historians with no
reference to the Seshat complexity index. More complex societies have worse
crises.

There is an obvious alternative explanation. Severity is a judgement made from
surviving evidence, and large, literate, well-excavated societies leave more of
it. Seshat's own coding density (`PropCoded`) correlates 0.66 with complexity.
So "bigger structures fall harder" and "we can see big falls better" predict the
same data.

Four tests, in increasing order of how hard they are to fool:

  1. Case level      Severity ~ complexity + coding density, on the coded cases.
                     Does the complexity coefficient survive the control?
  2. Discrimination  Region-century AUCs for each predictor alone and together.
                     If coding density alone does as well, that is the story.
  3. Detection bias  Does complexity predict the *number* of crises coded? If
                     complex societies simply get more crises recorded, severity
                     ratings are suspect for the same reason.
  4. Within region   Region fixed effects. Does complexity predict severity as a
                     region rises and falls over time, holding constant how
                     well studied that region is? This is the one that matters:
                     it cannot be explained by some regions being better
                     documented than others.

Outputs
    outputs/confound_test.json
    outputs/confound_test_cases.csv
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    CRISIS_CSV, INTERIM, OUTPUTS, PROCESSED, STEP, require, write_json,
    write_table, zscore,
)
from sklearn.metrics import roc_auc_score  # noqa: E402


def _load(stem: str):
    spec = importlib.util.spec_from_file_location(stem, HERE / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODEL = _load("04_model")
C8 = _load("08_crisis_outcome")


def ols(y: np.ndarray, X: np.ndarray, names: list[str],
        groups: np.ndarray | None = None) -> dict:
    """OLS with optional cluster-robust standard errors."""
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)

    if groups is not None:
        meat = np.zeros((k, k))
        for g in np.unique(groups):
            m = groups == g
            u = (X[m] * resid[m, None]).sum(axis=0)
            meat += np.outer(u, u)
        ng = len(np.unique(groups))
        scale = ng / max(ng - 1, 1)
        V = XtX_inv @ meat @ XtX_inv * scale
    else:
        s2 = (resid @ resid) / max(n - k, 1)
        V = XtX_inv * s2

    se = np.sqrt(np.clip(np.diag(V), 0, None))
    tss = ((y - y.mean()) ** 2).sum()
    return {
        "n": int(n),
        "r2": round(float(1 - (resid @ resid) / tss), 4) if tss > 0 else None,
        "terms": {
            nm: {"coef": round(float(b), 4), "se": round(float(s), 4),
                 "t": round(float(b / s), 2) if s > 0 else None,
                 "sig_5pct": bool(abs(b / s) > 1.96) if s > 0 else False}
            for nm, b, s in zip(["const"] + names, beta, se)
        },
    }


def build_case_table(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per matched crisis case: severity, complexity, coding density."""
    for enc in ("utf-8", "latin-1"):
        try:
            cdb = pd.read_csv(require(CRISIS_CSV), encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    cdb.columns = [str(c).strip() for c in cdb.columns]
    cdb["severity"] = pd.to_numeric(cdb.get("Severity"), errors="coerce")

    m = pd.read_csv(require(OUTPUTS / "crisisdb_matches.csv"))
    cdb = cdb.reset_index(drop=True)
    cdb["NGA"] = m["matched_NGA"]
    cdb["ok"] = m["matched"] & m["matched_NGA"].notna()

    span = []
    for _, r in cdb.iterrows():
        fb = (float(r["Polity.Date.From"]) if pd.notna(r.get("Polity.Date.From")) else -10000,
              float(r["Polity.Date.To"]) if pd.notna(r.get("Polity.Date.To")) else 2000)
        span.append(C8.parse_period(r.get("Crisis.Period"), fb))
    cdb["yr_from"] = [s[0] for s in span]

    p = panel.set_index(["NGA", "Time"])
    rows = []
    for _, r in cdb[cdb["ok"] & cdb["severity"].notna()].iterrows():
        t = int(np.round(r["yr_from"] / STEP) * STEP)
        key = (r["NGA"], t)
        if key not in p.index:
            cand = panel[panel["NGA"] == r["NGA"]]
            if not len(cand):
                continue
            t = int(cand.iloc[(cand["Time"] - t).abs().argsort()].iloc[0]["Time"])
            key = (r["NGA"], t)
        row = p.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        rows.append({
            "Crisis.Case": r.get("Crisis.Case"), "NGA": r["NGA"], "Time": t,
            "severity": float(r["severity"]),
            "complexity": float(row.get("C", np.nan)),
            "prop_coded": float(row.get("PropCoded", np.nan)),
        })
    out = pd.DataFrame(rows).dropna(subset=["severity", "complexity", "prop_coded"])
    return out


def main() -> int:
    panel = pd.read_csv(require(INTERIM / "panel.csv"))
    LAB = _load("02_labels")
    panel["C"] = LAB.complexity_series(panel)
    feat = pd.read_csv(require(PROCESSED / "features.csv"))

    res: dict = {}

    # --- 1. case level -------------------------------------------------------
    cases = build_case_table(panel)
    write_table(cases, OUTPUTS / "confound_test_cases.csv")
    print(f"1. Case level — {len(cases)} coded crises with severity, "
          f"complexity and coding density")
    print(f"   corr(complexity, coding density) = "
          f"{cases['complexity'].corr(cases['prop_coded']):.2f}")

    y = cases["severity"].to_numpy()
    zc = zscore(cases["complexity"]).to_numpy()
    zp = zscore(cases["prop_coded"]).to_numpy()
    grp = cases["NGA"].to_numpy()

    m1 = ols(y, zc[:, None], ["complexity"], grp)
    m2 = ols(y, zp[:, None], ["coding_density"], grp)
    m3 = ols(y, np.column_stack([zc, zp]), ["complexity", "coding_density"], grp)
    for nm, m in [("severity ~ complexity", m1),
                  ("severity ~ coding density", m2),
                  ("severity ~ both", m3)]:
        t = " · ".join(f"{k} {v['coef']:+.3f} (t {v['t']})"
                       for k, v in m["terms"].items() if k != "const")
        print(f"   {nm:<28} R2 {m['r2']}  {t}")
    a, b = m1["terms"]["complexity"]["coef"], m3["terms"]["complexity"]["coef"]
    shrink = 1 - b / a if a else None
    print(f"   complexity coefficient shrinks {shrink:.0%} when coding density "
          f"is controlled; still significant: "
          f"{m3['terms']['complexity']['sig_5pct']}")
    res["case_level"] = {"n": len(cases),
                         "corr_complexity_coding": round(
                             float(cases["complexity"].corr(cases["prop_coded"])), 3),
                         "complexity_only": m1, "coding_only": m2, "both": m3,
                         "complexity_coef_shrinkage": round(float(shrink), 3)}

    # --- 2. discrimination on the region-century outcome ---------------------
    lab, _ = C8.build_crisis_labels(panel)
    d = C8.horizon_outcome(feat.drop(columns=["y"]), lab, "y_severe")
    d = d[d["in_coverage"]].copy()
    d["y"] = d["y_y_severe"] if "y_y_severe" in d.columns else d["y_y_severe"]
    print(f"\n2. Discrimination — {len(d)} region-centuries, "
          f"{int(d['y'].sum())} severe-crisis events")
    aucs = {}
    for nm, cols in [("complexity alone", ["cx_level"]),
                     ("coding density alone", ["prop_coded"]),
                     ("both", ["cx_level", "prop_coded"])]:
        cv = MODEL.leave_one_group_out(d, cols, "NGA")
        aucs[nm] = (round(float(roc_auc_score(cv["y"], cv["p"])), 4)
                    if len(cv) and cv["y"].nunique() > 1 else None)
        print(f"   {nm:<24} AUC {aucs[nm]}")
    res["discrimination_auc"] = aucs

    # --- 3. detection bias ---------------------------------------------------
    cnt = (lab.groupby("NGA")[["y_frag_or_elite", "y_severe"]].sum()
           .join(panel.groupby("NGA")
                 .agg(mean_C=("C", "mean"), mean_pc=("PropCoded", "mean"),
                      n_cent=("Time", "size"))))
    cnt = cnt.dropna()
    r_c = cnt["mean_C"].corr(cnt["y_severe"])
    r_p = cnt["mean_pc"].corr(cnt["y_severe"])
    print(f"\n3. Detection bias — across {len(cnt)} regions, count of coded "
          f"severe crises correlates {r_c:.2f} with mean complexity, "
          f"{r_p:.2f} with mean coding density")
    res["detection_bias"] = {"n_regions": int(len(cnt)),
                             "corr_count_complexity": round(float(r_c), 3),
                             "corr_count_coding": round(float(r_p), 3)}

    # --- 4. within region ----------------------------------------------------
    # Region fixed effects: demean everything by region, so the estimate uses
    # only variation as a region rises and falls over its own history.
    cw = cases.copy()
    keep = cw.groupby("NGA")["severity"].transform("size") >= 3
    cw = cw[keep]
    for c in ("severity", "complexity", "prop_coded"):
        cw[c + "_d"] = cw[c] - cw.groupby("NGA")[c].transform("mean")
    print(f"\n4. Within region — {len(cw)} cases across "
          f"{cw['NGA'].nunique()} regions with 3+ coded crises")
    if len(cw) > 20:
        m4 = ols(cw["severity_d"].to_numpy(),
                 np.column_stack([cw["complexity_d"], cw["prop_coded_d"]]),
                 ["complexity_within", "coding_within"], cw["NGA"].to_numpy())
        t = " · ".join(f"{k} {v['coef']:+.3f} (t {v['t']}, "
                       f"{'sig' if v['sig_5pct'] else 'ns'})"
                       for k, v in m4["terms"].items() if k != "const")
        print(f"   R2 {m4['r2']}  {t}")
        res["within_region"] = m4
        verdict = ("complexity survives region fixed effects"
                   if m4["terms"]["complexity_within"]["sig_5pct"]
                   else "complexity does NOT survive region fixed effects")
    else:
        verdict = "too few within-region cases to test"
    res["verdict"] = verdict
    print(f"\n   VERDICT: {verdict}")

    write_json(res, OUTPUTS / "confound_test.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
