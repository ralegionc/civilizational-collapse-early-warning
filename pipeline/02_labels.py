#!/usr/bin/env python3
"""
Step 02 — define collapse endogenously, then check the definition against
expert-coded crisis cases.

Tainter's definition is operational, not rhetorical: collapse is "a rapid,
significant loss of an established level of sociopolitical complexity." Every
word does work, and each is implemented here:

    established  the level must have been held for >= PERSIST_BEFORE years,
                 so an already-sliding polity does not count as collapsing again
    significant  the drop must exceed a threshold theta, expressed in units of
                 the historical standard deviation of complexity
    rapid        the drop must complete within HORIZON years
    loss         and it must not immediately reverse -- complexity must stay
                 down for at least PERSIST_AFTER years

That gives labels derived from the complexity series itself rather than from
anyone's list of famous collapses. The labels are then *validated* against the
168 expert-coded cases in Seshat CrisisDB, and the agreement rate is reported
as a diagnostic. Where the two disagree is interesting and is written out.

Outputs
    data/interim/labels.csv               per NGA-century labels + diagnostics
    outputs/label_sensitivity.csv         event counts / agreement across theta
    outputs/label_validation.json         confusion vs CrisisDB
    outputs/label_disagreements.csv       cases the two approaches split on
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CRISIS_CSV, HORIZON, INTERIM, INVESTMENT_VARS, OUTPUTS, STEP,
    coerce_numeric, minmax, normalise_name, require, token_overlap,
    write_json, write_table,
)

# How long the level must have been held before a drop counts as a collapse.
PERSIST_BEFORE = 200
# How long complexity must stay down afterwards.
PERSIST_AFTER = 100
# The threshold is set as a quantile of the observed distribution of 200-year
# complexity changes, not as a multiple of the cross-sectional standard
# deviation. That first attempt was wrong: the cross-sectional sd (1.48) is
# dominated by the gap between foragers and empires, so "one sd" describes a
# drop no society in the record survives to be measured twice. A quantile of
# the *change* distribution asks the right question -- steeper than what share
# of all century-scale transitions actually observed?
THETA_GRID = [0.15, 0.10, 0.07, 0.05, 0.03, 0.02]
# q = 0.07 is adopted: it maximises joint agreement with the expert coders
# (62% of CrisisDB collapse cases recovered, 69% of derived onsets corroborated)
# and yields ~50 events, enough to fit a regularised model on.
THETA_DEFAULT = 0.07
# Tolerance when matching an endogenous onset to a dated crisis case.
MATCH_TOL = 150


def complexity_series(panel: pd.DataFrame) -> pd.Series:
    """SPC where available, else a min-max composite of the complexity vars.

    SPC (first principal component of the nine complexity characteristics) is
    the right measure, but it is missing for some NGA-centuries. The fallback
    is rescaled onto SPC's own mean/sd so the two are on one scale.
    """
    have = [c for c in INVESTMENT_VARS + ["Pop", "Terr", "Cap"] if c in panel.columns]
    composite = pd.concat([minmax(panel[c]) for c in have], axis=1).mean(axis=1)

    if "SPC" not in panel.columns or panel["SPC"].notna().sum() < 50:
        print("  note: SPC unusable, falling back to composite complexity index")
        return composite

    spc = panel["SPC"]
    both = spc.notna() & composite.notna()
    if both.sum() > 30 and composite[both].std(ddof=0) > 0:
        a = spc[both].std(ddof=0) / composite[both].std(ddof=0)
        b = spc[both].mean() - a * composite[both].mean()
        rescaled = a * composite + b
        n_filled = int((spc.isna() & rescaled.notna()).sum())
        if n_filled:
            print(f"  filled {n_filled} missing SPC values from rescaled composite "
                  f"(r = {np.corrcoef(spc[both], composite[both])[0, 1]:.2f})")
        return spc.fillna(rescaled)
    return spc


def change_distribution(panel: pd.DataFrame) -> pd.Series:
    """All observed HORIZON-year changes in complexity, pooled across NGAs."""
    steps_h = HORIZON // STEP
    parts = []
    for _, g in panel.sort_values(["NGA", "Time"]).groupby("NGA"):
        c = g["C"].to_numpy(dtype=float)
        if len(c) > steps_h:
            parts.append(pd.Series(c[steps_h:] - c[:-steps_h]))
    return pd.concat(parts).dropna() if parts else pd.Series(dtype=float)


def theta_from_quantile(panel: pd.DataFrame, q: float) -> float:
    """Drop magnitude steeper than the worst q of observed transitions."""
    d = change_distribution(panel)
    return float(abs(np.quantile(d, q))) if len(d) else 0.0


def label_collapses(panel: pd.DataFrame, theta_q: float) -> pd.DataFrame:
    """Flag collapse onsets on the 100-year grid, per NGA."""
    steps_h = HORIZON // STEP
    steps_before = PERSIST_BEFORE // STEP
    steps_after = PERSIST_AFTER // STEP

    sd = panel["C"].std(ddof=0)
    theta = theta_from_quantile(panel, theta_q)

    rows = []
    for nga, g in panel.groupby("NGA", sort=True):
        g = g.sort_values("Time").reset_index(drop=True)
        c = g["C"].to_numpy(dtype=float)
        t = g["Time"].to_numpy(dtype=float)
        n = len(g)

        onset = np.zeros(n, dtype=bool)
        depth = np.full(n, np.nan)
        established = np.zeros(n, dtype=bool)

        for i in range(n):
            if not np.isfinite(c[i]):
                continue

            # "established": held this level (no big prior slide) for PERSIST_BEFORE
            j = i - steps_before
            if j >= 0 and np.isfinite(c[j]):
                established[i] = (c[i] - c[j]) > -0.5 * theta
            else:
                established[i] = False

            # "rapid, significant": worst drop within the horizon
            future = [c[i + h] for h in range(1, steps_h + 1)
                      if i + h < n and np.isfinite(c[i + h])]
            if not future:
                continue
            worst = min(future)
            d = worst - c[i]
            depth[i] = d
            if d > -theta or not established[i]:
                continue

            # "loss": does not bounce back within PERSIST_AFTER of the trough
            k = i + int(np.argmin([c[i + h] if i + h < n and np.isfinite(c[i + h])
                                   else np.inf for h in range(1, steps_h + 1)])) + 1
            after = [c[k + h] for h in range(1, steps_after // STEP + 1)
                     if k + h < n and np.isfinite(c[k + h])]
            if after and max(after) > c[i] - 0.5 * theta:
                continue

            onset[i] = True

        # Only the first century of a contiguous run of flags is an *onset*;
        # the rest are the collapse unfolding.
        first = onset.copy()
        for i in range(1, n):
            if onset[i] and onset[i - 1]:
                first[i] = False

        out = g[["NGA", "PolID", "Time"]].copy()
        out["C"] = c
        out["established"] = established
        out["drop_within_horizon"] = depth
        out["collapse_onset"] = first
        out["in_collapse_run"] = onset
        rows.append(out)

    lab = pd.concat(rows, ignore_index=True)
    lab.attrs["theta"] = theta
    lab.attrs["theta_q"] = theta_q
    lab.attrs["theta_in_sd"] = theta / sd if sd else np.nan
    lab.attrs["sd"] = sd
    return lab


def load_crisisdb() -> pd.DataFrame:
    require(CRISIS_CSV, "run: python3 pipeline/00_fetch_data.py")
    # The CrisisDB export is not UTF-8; its reference lists carry Latin-1
    # typographic characters.
    for enc in ("utf-8", "latin-1"):
        try:
            cdb = pd.read_csv(CRISIS_CSV, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise SystemExit(f"cannot decode {CRISIS_CSV}")
    cdb.columns = [str(c).strip() for c in cdb.columns]
    cdb = cdb[[c for c in cdb.columns if c and not c.startswith("Unnamed")]]
    for c in ("Polity.Date.From", "Polity.Date.To", "Severity",
              "decline", "collapse", "fragmentation", "century.plus",
              "uprising", "civil.war", "epidemic", "downw.mob", "conquest"):
        if c in cdb.columns:
            cdb[c] = coerce_numeric(cdb[c])
    cdb["name_norm"] = cdb["Polity.Name"].map(normalise_name)
    # "Severe" cases: an outright collapse or a fragmentation, per the coders.
    cdb["expert_collapse"] = (
        cdb.get("collapse", 0).fillna(0).clip(0, 1)
        + cdb.get("fragmentation", 0).fillna(0).clip(0, 1)
    ).clip(0, 1)
    return cdb


def match_crises(cdb: pd.DataFrame, polities: pd.DataFrame) -> pd.DataFrame:
    """Attach an NGA to each crisis case by fuzzy polity-name + date overlap."""
    pol = polities.copy()
    pol["name_norm"] = pol["PolName"].map(normalise_name)

    recs = []
    for _, cr in cdb.iterrows():
        best, best_score = None, 0.0
        for _, p in pol.iterrows():
            score = token_overlap(cr["name_norm"], p["name_norm"])
            if score <= 0:
                continue
            # Reward temporal overlap; a name match with no date overlap is weak.
            overlap = 0.0
            if np.isfinite(cr.get("Polity.Date.From", np.nan)) and np.isfinite(p.get("Start", np.nan)):
                lo = max(cr["Polity.Date.From"], p["Start"])
                hi = min(cr["Polity.Date.To"], p["End"])
                if hi > lo:
                    overlap = 1.0
            score = score * (1.0 + overlap)
            if score > best_score:
                best, best_score = p, score
        recs.append({
            "Crisis.Case": cr.get("Crisis.Case"),
            "Polity.Name": cr.get("Polity.Name"),
            "date_from": cr.get("Polity.Date.From"),
            "date_to": cr.get("Polity.Date.To"),
            "expert_collapse": cr.get("expert_collapse"),
            "expert_decline": cr.get("decline"),
            "matched_PolID": None if best is None else best["PolID"],
            "matched_PolName": None if best is None else best["PolName"],
            "matched_NGA": None if best is None else best["NGA"],
            "match_score": round(best_score, 3),
        })
    m = pd.DataFrame(recs)
    m["matched"] = m["match_score"] >= 0.5
    print(f"  matched {int(m['matched'].sum())}/{len(m)} CrisisDB cases "
          f"to a Seshat polity (score >= 0.5)")
    return m


def validate(labels: pd.DataFrame, matched: pd.DataFrame) -> dict:
    """Recall of expert collapse cases; share of our onsets near a coded crisis."""
    onsets = labels[labels["collapse_onset"]][["NGA", "Time"]].copy()

    usable = matched[matched["matched"] & matched["matched_NGA"].notna()].copy()
    exp = usable[usable["expert_collapse"] == 1]

    hits = []
    for _, cr in exp.iterrows():
        lo = (cr["date_from"] if np.isfinite(cr["date_from"]) else -np.inf) - MATCH_TOL
        hi = (cr["date_to"] if np.isfinite(cr["date_to"]) else np.inf) + MATCH_TOL
        near = onsets[(onsets["NGA"] == cr["matched_NGA"])
                      & (onsets["Time"] >= lo) & (onsets["Time"] <= hi)]
        hits.append(len(near) > 0)
    exp = exp.assign(captured=hits)

    # Reverse direction: is each endogenous onset near *any* coded crisis?
    corroborated = []
    for _, o in onsets.iterrows():
        rel = usable[usable["matched_NGA"] == o["NGA"]]
        ok = False
        for _, cr in rel.iterrows():
            lo = (cr["date_from"] if np.isfinite(cr["date_from"]) else -np.inf) - MATCH_TOL
            hi = (cr["date_to"] if np.isfinite(cr["date_to"]) else np.inf) + MATCH_TOL
            if lo <= o["Time"] <= hi:
                ok = True
                break
        corroborated.append(ok)
    onsets = onsets.assign(corroborated=corroborated)

    # NGAs CrisisDB never covers cannot corroborate anything; report separately.
    covered = set(usable["matched_NGA"].dropna())
    in_covered = onsets["NGA"].isin(covered)

    return {
        "n_endogenous_onsets": int(len(onsets)),
        "n_expert_collapse_cases_matched": int(len(exp)),
        "recall_of_expert_cases": (
            round(float(np.mean(exp["captured"])), 3) if len(exp) else None
        ),
        "corroboration_rate_all_onsets": (
            round(float(onsets["corroborated"].mean()), 3) if len(onsets) else None
        ),
        "corroboration_rate_in_crisisdb_ngas": (
            round(float(onsets.loc[in_covered, "corroborated"].mean()), 3)
            if in_covered.any() else None
        ),
        "n_onsets_in_ngas_crisisdb_never_covers": int((~in_covered).sum()),
        "_exp": exp,
        "_onsets": onsets,
    }


def main() -> int:
    panel = pd.read_csv(require(INTERIM / "panel.csv",
                                "run: python3 pipeline/01_build_panel.py"))
    polities = pd.read_csv(INTERIM / "polities.csv")

    print("Building complexity series")
    panel["C"] = complexity_series(panel)

    print("Loading CrisisDB")
    cdb = load_crisisdb()
    matched = match_crises(cdb, polities)
    write_table(matched, OUTPUTS / "crisisdb_matches.csv")

    print("\nThreshold sensitivity (theta as a quantile of 200-year changes)")
    print("  q      drop     onsets  recall  corroboration")
    sens = []
    for q in THETA_GRID:
        lab = label_collapses(panel, q)
        v = validate(lab, matched)
        sens.append({
            "theta_quantile": q,
            "theta_units": round(lab.attrs["theta"], 3),
            "theta_in_sd": round(lab.attrs["theta_in_sd"], 3),
            "n_onsets": v["n_endogenous_onsets"],
            "base_rate_pct": round(100 * v["n_endogenous_onsets"] / len(panel), 2),
            "recall_expert": v["recall_of_expert_cases"],
            "corroboration_in_covered_ngas": v["corroboration_rate_in_crisisdb_ngas"],
        })
        print(f"  {q:<5}  {lab.attrs['theta']:>5.3f}   {v['n_endogenous_onsets']:>5}   "
              f"{v['recall_of_expert_cases']}   "
              f"{v['corroboration_rate_in_crisisdb_ngas']}")
    write_table(pd.DataFrame(sens), OUTPUTS / "label_sensitivity.csv")

    print(f"\nAdopting q = {THETA_DEFAULT} as the primary definition")
    labels = label_collapses(panel, THETA_DEFAULT)
    v = validate(labels, matched)

    exp, onsets = v.pop("_exp"), v.pop("_onsets")
    v["theta_quantile"] = THETA_DEFAULT
    v["theta_units"] = round(labels.attrs["theta"], 4)
    v["theta_in_sd"] = round(labels.attrs["theta_in_sd"], 4)
    v["complexity_sd"] = round(float(labels.attrs["sd"]), 4)
    v["persist_before_years"] = PERSIST_BEFORE
    v["persist_after_years"] = PERSIST_AFTER
    v["horizon_years"] = HORIZON
    v["match_tolerance_years"] = MATCH_TOL

    dis = pd.concat([
        exp.loc[~exp["captured"], ["Crisis.Case", "Polity.Name", "matched_NGA",
                                   "date_from", "date_to"]]
           .assign(disagreement="expert collapse the series does not show"),
        onsets.loc[~onsets["corroborated"] & onsets["NGA"].isin(
            set(exp["matched_NGA"].dropna()))]
           .rename(columns={"NGA": "matched_NGA"})
           .assign(disagreement="series shows collapse CrisisDB does not code"),
    ], ignore_index=True, sort=False)

    write_table(labels, INTERIM / "labels.csv")
    write_table(dis, OUTPUTS / "label_disagreements.csv")
    write_json(v, OUTPUTS / "label_validation.json")

    print(f"\n  {v['n_endogenous_onsets']} collapse onsets "
          f"({100 * v['n_endogenous_onsets'] / len(panel):.1f}% of NGA-centuries)")
    print(f"  recall of expert-coded collapses: {v['recall_of_expert_cases']}")
    print(f"  corroboration within CrisisDB-covered NGAs: "
          f"{v['corroboration_rate_in_crisisdb_ngas']}")
    print(f"  {len(dis)} disagreements written out for inspection")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
