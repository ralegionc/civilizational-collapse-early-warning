#!/usr/bin/env python3
"""
Step 01 — assemble the historical NGA-century panel from Seshat Equinox2020.

Seshat's time series live in several sheets of one workbook, on a shared
(NGA, PolID, Time) key at 100-year resolution. This step merges them, drops the
duplicate rows Seshat flags for polities that span several Natural Geographic
Areas, and emits one tidy panel plus the multiple-imputation draws.

Outputs
    data/interim/panel.csv            one row per NGA-century
    data/interim/polities.csv         polity metadata (start/end/region)
    data/interim/scale_mi.csv         multiple-imputation draws for Pop/Terr/Cap
    data/interim/panel_coverage.json  how much of the panel is actually coded
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BENEFIT_VARS, EXTERNAL_CONFLICT_VARS, INTERIM, INTERNAL_CONFLICT_VARS,
    INVESTMENT_VARS, SESHAT_XLSX, STEP, coerce_numeric, require, write_json,
    write_table,
)

KEY = ["NGA", "PolID", "Time"]

# Extra TSDat123 columns worth carrying: conflict, scale-of-force, and the
# institutional-adoption variables used to measure loss of adaptive capacity.
TS_EXTRA = (
    INTERNAL_CONFLICT_VARS
    + EXTERNAL_CONFLICT_VARS
    + [
        "ArmySize", "LargestArmy", "MaxLogLag",
        "AdmLev", "MilLev", "ReligLev", "SettlHier",
        "FullTBur", "ExamSyst", "MeritProm", "Judge", "Lawyer", "LegCode",
        "Irrigation", "WaterSuppl", "Market", "FoodStor", "Road", "Bridge",
        "Canal", "Port", "Courier", "PostService",
        "Script", "Calendar", "History", "Philosophy", "SciLit", "Article",
        "Token", "PrecMetal", "IndigCoin", "PaperCurr",
        "Sack", "SettlDestr", "Enslavement", "TargMassacre",
    ]
)


def read_sheet(name: str) -> pd.DataFrame:
    df = pd.read_excel(SESHAT_XLSX, sheet_name=name)
    # These sheets are padded with blank rows out to a round number.
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def drop_duplicate_rows(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Seshat marks rows that duplicate a polity already counted in another NGA.

    Leaving them in double-counts wide empires (Rome appears in Latium, Egypt,
    Konya Plain...) and inflates the effective sample size.
    """
    if "Dupl" not in df.columns:
        return df
    before = len(df)
    out = df[df["Dupl"].astype(str).str.strip().str.lower().eq("n")].copy()
    print(f"  {label}: dropped {before - len(out):,} duplicate rows -> {len(out):,}")
    return out.drop(columns=[c for c in ("Dupl", "uniq") if c in out.columns])


def main() -> int:
    require(
        SESHAT_XLSX,
        "run: python3 pipeline/00_fetch_data.py",
    )

    print("Reading Equinox2020 sheets")
    imp = drop_duplicate_rows(read_sheet("ImpSCDat"), "ImpSCDat")
    aggr = drop_duplicate_rows(read_sheet("AggrSCWarAgriRelig"), "AggrSCWarAgriRelig")
    spc = drop_duplicate_rows(read_sheet("SPC_MilTech"), "SPC_MilTech")
    ts = drop_duplicate_rows(read_sheet("TSDat123"), "TSDat123")
    polities = read_sheet("Polities")
    ngas = read_sheet("NGAs")

    for df in (imp, aggr, spc, ts):
        df["Time"] = coerce_numeric(df["Time"]).astype("Int64")

    # --- merge -------------------------------------------------------------
    panel = imp[KEY + [c for c in INVESTMENT_VARS + BENEFIT_VARS if c in imp.columns]]

    aggr_cols = [c for c in ["Agri", "MSP", "HS", "PropCoded", "Hier4",
                             "Metal", "Project", "Weapon", "Animal", "Armor",
                             "Defense", "Cavalry", "Iron"] if c in aggr.columns]
    panel = panel.merge(aggr[KEY + aggr_cols], on=KEY, how="left")

    spc_cols = [c for c in ["SPC", "MilTech"] if c in spc.columns]
    panel = panel.merge(spc[KEY + spc_cols], on=KEY, how="left")

    ts_cols = [c for c in TS_EXTRA if c in ts.columns]
    missing_ts = sorted(set(TS_EXTRA) - set(ts_cols))
    if missing_ts:
        print(f"  note: {len(missing_ts)} TSDat123 column(s) absent: {missing_ts[:8]}...")
    panel = panel.merge(ts[KEY + ts_cols], on=KEY, how="left")

    # --- coerce everything numeric except the keys -------------------------
    for c in panel.columns:
        if c not in ("NGA", "PolID"):
            panel[c] = coerce_numeric(panel[c])

    # --- polity metadata ---------------------------------------------------
    polities.columns = [str(c).strip() for c in polities.columns]
    if "Dupl" in polities.columns:
        polities = polities[
            polities["Dupl"].astype(str).str.strip().str.lower().eq("n")
        ]
    for c in ("Start", "End"):
        if c in polities.columns:
            polities[c] = coerce_numeric(polities[c])
    keep_pol = [c for c in ["NGA", "PolName", "PolID", "Start", "End",
                            "World Region", "Complexity", "Language",
                            "Genus", "Family"] if c in polities.columns]
    polities = polities[keep_pol].drop_duplicates(subset=["PolID"], keep="first")

    panel = panel.merge(
        polities[[c for c in ["PolID", "PolName", "World Region", "Start", "End"]
                  if c in polities.columns]],
        on="PolID", how="left",
    )
    panel = panel.rename(columns={"Start": "PolStart", "End": "PolEnd",
                                  "World Region": "Region"})

    if "Subregion" in ngas.columns:
        panel = panel.merge(ngas[["NGA", "Subregion"]].drop_duplicates(),
                            on="NGA", how="left")

    # --- sanity: enforce the 100-year grid ---------------------------------
    panel = panel.sort_values(["NGA", "Time"]).reset_index(drop=True)
    dupe_key = panel.duplicated(subset=["NGA", "Time"], keep=False)
    if dupe_key.any():
        print(f"  WARNING: {dupe_key.sum()} rows share an (NGA, Time) key; "
              "keeping the row with the highest PropCoded")
        panel["_pc"] = panel.get("PropCoded", pd.Series(0.0, index=panel.index)).fillna(0)
        panel = (panel.sort_values(["NGA", "Time", "_pc"])
                      .drop_duplicates(subset=["NGA", "Time"], keep="last")
                      .drop(columns="_pc"))

    # Seshat's coverage is not gap-free: 13 NGAs skip one or more centuries.
    # Downstream, lags are taken positionally, so a skipped century would
    # silently turn a 300-year window into a 600-year one. Reindexing onto the
    # complete grid makes position and time the same thing again; the inserted
    # rows stay all-NaN and are dropped from the risk set later.
    filled = []
    n_inserted = 0
    for nga, g in panel.groupby("NGA", sort=True):
        g = g.sort_values("Time")
        full = np.arange(int(g["Time"].min()), int(g["Time"].max()) + STEP, STEP)
        g2 = g.set_index("Time").reindex(full)
        n_inserted += int(g2["PolID"].isna().sum())
        g2["NGA"] = nga
        g2.index.name = "Time"
        filled.append(g2.reset_index())
    panel = pd.concat(filled, ignore_index=True)
    if n_inserted:
        print(f"  inserted {n_inserted} empty rows to close gaps in the "
              f"{STEP}-year grid (13 NGAs skip centuries)")

    panel["polity_age"] = panel["Time"].astype(float) - panel["PolStart"]

    # --- multiple-imputation draws -----------------------------------------
    mi_frames = []
    for sheet in ("Scale_MI", "Class_MI"):
        try:
            mi = read_sheet(sheet)
        except ValueError:
            print(f"  note: sheet {sheet} not found, skipping")
            continue
        mi = drop_duplicate_rows(mi, sheet)
        mi["Time"] = coerce_numeric(mi["Time"]).astype("Int64")
        mi["_sheet"] = sheet
        mi_frames.append(mi)
    if mi_frames:
        mi_all = pd.concat(mi_frames, ignore_index=True, sort=False)
        write_table(mi_all, INTERIM / "scale_mi.csv")

    # --- coverage report ----------------------------------------------------
    core = [c for c in INVESTMENT_VARS + BENEFIT_VARS + ["SPC", "Agri"]
            if c in panel.columns]
    coverage = {
        "n_rows": int(len(panel)),
        "n_ngas": int(panel["NGA"].nunique()),
        "n_polities": int(panel["PolID"].nunique()),
        "time_range": [int(panel["Time"].min()), int(panel["Time"].max())],
        "pct_nonmissing": {
            c: round(100 * panel[c].notna().mean(), 1) for c in core
        },
        "mean_propcoded": (
            round(float(panel["PropCoded"].mean()), 1)
            if "PropCoded" in panel.columns else None
        ),
        "rows_per_nga": panel.groupby("NGA").size().to_dict(),
    }

    print("\nPanel assembled")
    print(f"  {coverage['n_rows']:,} NGA-centuries, {coverage['n_ngas']} NGAs, "
          f"{coverage['n_polities']} polities, "
          f"{coverage['time_range'][0]} to {coverage['time_range'][1]}")
    thin = {k: v for k, v in coverage["pct_nonmissing"].items() if v < 60}
    if thin:
        print(f"  thinly coded (<60% present): {thin}")

    write_table(panel, INTERIM / "panel.csv")
    write_table(polities, INTERIM / "polities.csv")
    write_json(coverage, INTERIM / "panel_coverage.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
