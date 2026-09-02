#!/usr/bin/env python3
"""
Step 06 — assemble the deliverable workbook.

Five sheets: a read-me that states the caveats before anyone sees a number, the
headline ranking, the states held out of it, the historical coefficients, and
the validation record including the results that undercut the model.

Outputs
    outputs/collapse_fragility_ranking.xlsx
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, require  # noqa: E402

FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F3864")
HDR_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY = Font(name=FONT, size=10)
TITLE = Font(name=FONT, bold=True, size=13, color="1F3864")
NOTE = Font(name=FONT, size=9, italic=True, color="595959")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def style_header(ws, row: int, ncols: int) -> None:
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill, cell.font = HDR_FILL, HDR_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border = BOX
    ws.freeze_panes = ws.cell(row=row + 1, column=1)


def write_frame(ws, df: pd.DataFrame, start: int = 1,
                numfmt: dict | None = None) -> int:
    numfmt = numfmt or {}
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=start, column=j, value=str(col))
    style_header(ws, start, len(df.columns))
    for i, (_, r) in enumerate(df.iterrows(), start=start + 1):
        for j, col in enumerate(df.columns, start=1):
            v = r[col]
            if pd.isna(v):
                v = None
            elif hasattr(v, "item"):
                v = v.item()
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = BODY
            cell.border = BOX
            if col in numfmt:
                cell.number_format = numfmt[col]
    for j, col in enumerate(df.columns, start=1):
        width = max(len(str(col)) + 2,
                    *(len(str(x)) + 2 for x in df[col].head(200).fillna("")))
        ws.column_dimensions[get_column_letter(j)].width = min(max(width, 9), 42)
    return start + len(df) + 1


def readme_sheet(ws, meta: dict, val: dict, lab: dict) -> None:
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 96
    rows = [
        ("TITLE", "Civilizational collapse early warning — contemporary fragility ranking"),
        ("", ""),
        ("What this is",
         "Structural resemblance between present-day states and the configurations that "
         "preceded collapse in 35 world regions over roughly 10,000 years of Seshat data."),
        ("What this is not",
         "A forecast. The scores are not probabilities, they are not calibrated, and they "
         "carry no timescale. A state can rank high and persist for a century."),
        ("", ""),
        ("READ THIS FIRST",
         "The result is negative. Four findings, in the order they undo each other."),
        ("1. It looks strong",
         f"Out-of-sample AUC {val['leave_one_region_out']['auc']} across 35 "
         f"leave-one-region-out folds, against a permutation null whose 95th percentile is "
         f"{val['permutation_null']['p95_auc']}."),
        ("2. One variable beats all 25",
         "How complex a society already is scores AUC 0.855 alone; the full 25-feature model "
         "scores 0.813. Every mechanism Tainter proposes adds nothing out of sample once you "
         "know the level."),
        ("3. A mechanism-free null reproduces most of it",
         "Random walks whose step size depends on complexity and nothing else reach AUC 0.781 "
         "(max 0.849 over 55 draws) against the observed 0.855. Roughly 79% of the gap between "
         "chance and the headline number comes from the definitional coupling: collapse IS loss "
         "of complexity, so only complex societies are eligible for it."),
        ("4. Conditional on level, nothing predicts",
         "Residualising the mechanism features on complexity at fit time — the correct "
         "specification, since that is how they are applied to modern states — drops "
         "out-of-sample AUC to 0.599, BELOW the permutation null. These are the coefficients "
         "that produce the ranking in this workbook."),
        ("5. On an independent outcome, nothing",
         "The defence against 2-4 is that complexity loss is nearly a restatement of "
         "complexity, so the test was unfair. Tested instead against 169 historian-coded "
         "crisis episodes — fragmentation, elite downward mobility, mass killing, ordinal "
         "severity, none of which touches the complexity index — the mechanism features land "
         "AT OR BELOW CHANCE (AUC 0.494 and 0.412; permutation p 0.63 and 1.00)."),
        ("What does survive",
         "Complexity level alone predicts crisis SEVERITY at AUC 0.732 against that "
         "independent outcome, and it survives every confound test: coding density predicts "
         "severity at R2 0.002 and AUC 0.521, and the effect holds WITHIN regions under fixed "
         "effects (+0.717 severity points per sd, clustered t 2.56). More complex societies "
         "have worse crises. That is Tainter's conclusion without Tainter's mechanism — the "
         "scale of the fall tracks the height of the structure, and how the structure was "
         "managed adds nothing."),
        ("So how should the ranking be read?",
         f"As a demonstration of a failed transfer, not as a result. The fitted ranking and a "
         f"theory-weighted ranking of the same constructs correlate "
         f"{meta['spearman_fitted_vs_theory']}. Do not use these numbers for anything."),
        ("", ""),
        ("Collapse, defined",
         f"Not taken from a list of famous disasters. Tainter's own definition — a rapid, "
         f"significant loss of an established level of sociopolitical complexity — implemented "
         f"as four testable conditions on the complexity series. Threshold: a drop steeper "
         f"than {int(lab['theta_quantile']*100)}% of all observed 200-year transitions."),
        ("Checked against experts",
         f"{lab['recall_of_expert_cases']:.0%} of the expert-coded collapse cases in Seshat "
         f"CrisisDB are recovered by that definition, and {lab['corroboration_rate_in_crisisdb_ngas']:.0%} "
         f"of the derived onsets fall near a coded crisis. Disagreements are listed in "
         f"label_disagreements.csv rather than smoothed away."),
        ("", ""),
        ("Why some states are excluded",
         "A state already contracting is not at risk of *beginning* a collapse, so it leaves "
         "the risk set — exactly as mid-collapse centuries do in the historical fit. Without "
         "that filter the model rates Syria the safest state on earth, because it reads a "
         "vanished state apparatus as an absence of fragile complexity."),
        ("Governance data missing",
         "V-Dem could not be loaded and no usable mirror exists, so corruption, polarisation "
         "and civil-society measures are absent. State capacity is proxied by registration "
         "completeness, statistical capacity and tax take."),
        ("", ""),
        ("The biggest limitation",
         "Construct validity, not statistics. 'Information systems' in a Bronze Age polity and "
         "fixed-broadband subscriptions are not one variable in different clothing. No "
         "confidence interval in this workbook covers the risk that the analogy is simply wrong."),
        ("", ""),
        ("Sources",
         "Seshat Global History Databank (Equinox2020, CC BY-NC-SA) · Seshat CrisisDB 2023.03 · "
         "World Bank World Development Indicators · Tainter 1988 · Turchin et al. PNAS 2018"),
    ]
    r = 1
    for k, v in rows:
        if k == "TITLE":
            ws.cell(row=r, column=1, value=v).font = TITLE
            r += 1
            continue
        a = ws.cell(row=r, column=1, value=k)
        b = ws.cell(row=r, column=2, value=v)
        a.font = Font(name=FONT, bold=True, size=10)
        b.font = NOTE if not k else BODY
        b.alignment = Alignment(wrap_text=True, vertical="top")
        a.alignment = Alignment(vertical="top")
        ws.row_dimensions[r].height = max(15, 13 * (1 + len(str(v)) // 95))
        r += 1


def main() -> int:
    from openpyxl import Workbook

    rank = pd.read_csv(require(OUTPUTS / "contemporary_ranking.csv",
                               "run: python3 pipeline/05_contemporary.py"))
    coefs = pd.read_csv(OUTPUTS / "model_coefficients.csv")
    nested = pd.read_csv(OUTPUTS / "nested_model_comparison.csv")
    sens = pd.read_csv(OUTPUTS / "label_sensitivity.csv")
    val = json.loads((OUTPUTS / "model_validation.json").read_text())
    meta = json.loads((OUTPUTS / "contemporary_coverage.json").read_text())
    lab = json.loads((OUTPUTS / "label_validation.json").read_text())

    cols = ["rank", "country", "iso3", "band", "hazard_score", "hazard_lo10",
            "hazard_hi90", "theory_score", "hazard_score_unresidualised",
            "hazard_score_full_model", "coverage", "brittleness_raw",
            "fiscal_strain", "elite_overproduction", "immiseration",
            "state_capacity", "adaptive_capacity", "cx_trend", "population"]
    cols = [c for c in cols if c in rank.columns]

    head = (rank[rank["in_headline_ranking"]]
            .sort_values("hazard_score", ascending=False)[cols])
    held = (rank[~rank["in_headline_ranking"]]
            .sort_values("theory_score", ascending=False)
            [[c for c in ["country", "iso3", "status", "theory_score",
                          "hazard_score", "cx_trend", "coverage"]
              if c in rank.columns]])

    nf = {c: "0.00" for c in cols if c not in ("rank", "country", "iso3", "band",
                                               "population")}
    nf["coverage"] = "0%"
    nf["population"] = "#,##0"
    nf["rank"] = "0"

    wb = Workbook()
    readme_sheet(wb.active, meta, val, lab)
    wb.active.title = "Read me first"

    ws = wb.create_sheet("Ranking")
    ws.cell(row=1, column=1,
            value="Structural fragility — states at risk of onset").font = TITLE
    ws.cell(row=2, column=1,
            value="WARNING: the coefficients behind these scores score AUC 0.599 out of "
                  "sample — below the permutation null. See 'Read me first'. Included to "
                  "show what a failed transfer produces, not for use.").font = Font(
        name=FONT, size=9, italic=True, color="C00000")
    end = write_frame(ws, head, start=4, numfmt=nf)
    n = len(head)
    ws.conditional_formatting.add(
        f"E5:E{4 + n}",
        ColorScaleRule(start_type="min", start_color="F7F7F7",
                       end_type="max", end_color="C00000"))
    ws.cell(row=end + 1, column=1,
            value="hazard_score: transfer model on development-residualised features. "
                  "theory_score: flat theory weights, no historical fitting — it "
                  f"correlates {meta['spearman_fitted_vs_theory']} with the hazard score, "
                  "which is the honest measure of how unstable this transfer is.").font = NOTE

    ws2 = wb.create_sheet("Held out")
    ws2.cell(row=1, column=1, value="States outside the headline ranking").font = TITLE
    ws2.cell(row=2, column=1,
             value="'Already contracting' states are past the onset question this model "
                   "asks; several score highest of all on the theory-weighted index.").font = NOTE
    write_frame(ws2, held, start=4,
                numfmt={"theory_score": "0.00", "hazard_score": "0.00",
                        "cx_trend": "0.000", "coverage": "0%"})

    ws3 = wb.create_sheet("Historical model")
    ws3.cell(row=1, column=1,
             value="What predicts collapse in the historical record").font = TITLE
    ws3.cell(row=2, column=1,
             value="Standardised log-odds per 1 sd, ridge-penalised, with 95% intervals "
                   "from a 400-draw region-clustered bootstrap. Features are correlated; "
                   "individual signs are not stable and should not be read alone.").font = NOTE
    e = write_frame(ws3, coefs.head(25), start=4,
                    numfmt={c: "0.000" for c in coefs.columns
                            if coefs[c].dtype.kind == "f"})
    ws3.cell(row=e + 1, column=1, value="Nested model comparison").font = TITLE
    write_frame(ws3, nested, start=e + 3, numfmt={"auc": "0.000", "ap": "0.000"})

    ws4 = wb.create_sheet("Validation")
    rows = [
        ("Observations (region-centuries at risk)", val["n_observations"]),
        ("Collapse onsets", val["n_events"]),
        ("Base rate", val["leave_one_region_out"]["base_rate"]),
        ("Leave-one-region-out AUC", val["leave_one_region_out"]["auc"]),
        ("Average precision", val["leave_one_region_out"]["ap"]),
        ("Lift over base rate", val["leave_one_region_out"]["lift_over_base"]),
        ("Permutation null, mean AUC", val["permutation_null"]["mean_auc"]),
        ("Permutation null, 95th percentile", val["permutation_null"]["p95_auc"]),
        ("Clears the null?", "yes" if val["beats_permutation_p95"] else "no"),
        ("Beats best single feature?",
         "yes" if val["beats_best_single_feature"] else "NO — complexity level alone is better"),
        ("", ""),
        ("Time-blocked AUC, train < 500 BCE", val["time_blocked"][0].get("auc")),
        ("Time-blocked AUC, train < 1 CE", val["time_blocked"][1].get("auc")),
        ("Time-blocked AUC, train < 500 CE", val["time_blocked"][2].get("auc")),
        ("Time-blocked AUC, train < 1000 CE", val["time_blocked"][3].get("auc")),
        ("", ""),
        ("Expert-coded cases matched", lab["n_expert_collapse_cases_matched"]),
        ("Recall of expert collapse cases", lab["recall_of_expert_cases"]),
        ("Onsets corroborated by CrisisDB", lab["corroboration_rate_in_crisisdb_ngas"]),
    ]
    try:
        sn = pd.read_csv(OUTPUTS / "synthetic_null_summary.csv")
        lc = sn[(sn["null"] == "level_cond") & (sn.metric == "auc_level_only")]
        if len(lc):
            r0 = lc.iloc[0]
            rows += [
                ("", ""),
                ("SYNTHETIC NULL (no mechanism at all)", ""),
                ("Level-only AUC, mechanism-free data", r0["null_mean"]),
                ("  its 95th percentile", r0["null_p95"]),
                ("  its maximum over all draws", r0["null_max"]),
                ("Observed level-only AUC", r0["observed"]),
                ("Share of the chance-to-observed gap that",
                 f"{(r0['null_mean']-0.5)/(r0['observed']-0.5):.0%} — reproducible with no mechanism"),
            ]
    except Exception:
        pass

    try:
        cm = pd.read_csv(OUTPUTS / "crisis_model_comparison.csv")
        rows += [("", ""), ("INDEPENDENT OUTCOME (CrisisDB consequences)", "")]
        for _, r in cm.iterrows():
            rows.append((f"  {r['outcome']} — {r['model']}", r["auc"]))
    except Exception:
        pass

    ws4.cell(row=1, column=1, value="Validation record").font = TITLE
    ws4.column_dimensions["A"].width = 42
    ws4.column_dimensions["B"].width = 46
    for i, (k, v) in enumerate(rows, start=3):
        ws4.cell(row=i, column=1, value=k).font = Font(name=FONT, bold=bool(k), size=10)
        ws4.cell(row=i, column=2, value=v).font = BODY
    e = len(rows) + 5
    ws4.cell(row=e, column=1, value="Collapse-threshold sensitivity").font = TITLE
    write_frame(ws4, sens, start=e + 2)

    out = OUTPUTS / "collapse_fragility_ranking.xlsx"
    wb.save(out)
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
