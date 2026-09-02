#!/usr/bin/env python3
"""
Step 04 — fit and honestly validate the early-warning model.

Specification: discrete-time survival. Each NGA-century in the risk set
contributes one observation; the outcome is whether a collapse onset falls in
the following HORIZON years. The link is complementary log-log, which is the
discrete-time analogue of a proportional-hazards model, so coefficients read as
log hazard ratios per century.

Two fits are produced deliberately:
  * a ridge-penalised logistic model, used for all out-of-sample prediction,
    because with ~1,200 observations and 25 correlated features an unpenalised
    fit will overfit;
  * an unpenalised cloglog GLM, used only for interpretable coefficients and
    confidence intervals, with the interval widths coming from an NGA-clustered
    bootstrap rather than the naive standard errors (observations within a
    region are anything but independent).

Validation is adversarial on purpose:
  * leave-one-NGA-out - 35 geographic folds, the honest test of transfer
  * time-blocked      - train on antiquity, predict the medieval and later
  * baselines         - base rate, complexity level alone, conflict alone
  * permutation test  - labels shuffled within NGA, 200 draws, to see what AUC
                        this pipeline produces from noise alone

Outputs
    outputs/model_coefficients.csv
    outputs/model_validation.json
    outputs/cv_predictions.csv
    outputs/model_card.json          everything 05 needs to score modern states
    outputs/figures/*.png
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FIGURES, HORIZON, OUTPUTS, PROCESSED, require, write_json, write_table,
)

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, brier_score_loss, roc_auc_score, roc_curve,
)

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 20260810
N_BOOT = 400
N_PERM = 200
RIDGE_C = 0.25  # inverse regularisation strength; small = strong shrinkage


# ---------------------------------------------------------------- preprocessing

class Preprocessor:
    """Median-impute (with missingness flags) then standardise.

    Fitted statistics are stored as plain floats so the whole thing can be
    written to JSON and re-applied to modern data without unpickling anything.
    """

    def __init__(self, features: list[str], flag_threshold: float = 0.10):
        self.features = features
        self.flag_threshold = flag_threshold
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.sds: dict[str, float] = {}
        self.flagged: list[str] = []

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        for c in self.features:
            col = pd.to_numeric(X[c], errors="coerce")
            self.medians[c] = float(col.median()) if col.notna().any() else 0.0
            if col.isna().mean() > self.flag_threshold:
                self.flagged.append(c)
        Z = self._impute(X)
        for c in Z.columns:
            self.means[c] = float(Z[c].mean())
            sd = float(Z[c].std(ddof=0))
            self.sds[c] = sd if sd > 1e-9 else 1.0
        return self

    def _impute(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.features:
            col = pd.to_numeric(X.get(c), errors="coerce")
            if col is None:
                col = pd.Series(np.nan, index=X.index)
            out[c] = col.fillna(self.medians.get(c, 0.0))
        for c in self.flagged:
            col = pd.to_numeric(X.get(c), errors="coerce")
            out[f"{c}__missing"] = col.isna().astype(float)
        return pd.DataFrame(out, index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self._impute(X)
        for c in Z.columns:
            Z[c] = (Z[c] - self.means.get(c, 0.0)) / self.sds.get(c, 1.0)
        return Z[list(self.means.keys())]

    @property
    def columns(self) -> list[str]:
        return list(self.means.keys())

    def to_dict(self) -> dict:
        return {
            "features": self.features,
            "flagged": self.flagged,
            "medians": self.medians,
            "means": self.means,
            "sds": self.sds,
            "columns": self.columns,
        }


def residualise_on_level(df: pd.DataFrame, feats: list[str],
                         level_col: str = "cx_level") -> pd.DataFrame:
    """Regress each feature on complexity level and keep the residual.

    Without this the coefficients are estimated on raw features but applied, in
    step 05, to level-residualised modern features — a mismatch that quietly
    invalidates the transfer. Residualising here makes every coefficient mean
    "per standard deviation of this indicator, holding complexity fixed", which
    is the only quantity that can honestly cross the gap to the present, since
    modern states have no counterpart anywhere in the historical level range.

    The regression is y-independent, so fitting it on the full sample rather
    than per fold introduces no label leakage.
    """
    if level_col not in df.columns:
        return df
    out = df.copy()
    lvl = pd.to_numeric(df[level_col], errors="coerce")
    for c in feats:
        if c == level_col or c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        ok = v.notna() & lvl.notna()
        if ok.sum() < 30 or lvl[ok].std(ddof=0) == 0:
            continue
        A = np.column_stack([np.ones(int(ok.sum())), lvl[ok].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, v[ok].to_numpy(), rcond=None)
        res = v.astype(float).copy()
        res.loc[ok] = v[ok].to_numpy() - A @ beta
        res.loc[~ok] = np.nan
        out[c] = res
    return out


def fit_ridge(Z: pd.DataFrame, y: np.ndarray) -> LogisticRegression:
    m = LogisticRegression(
        penalty="l2", C=RIDGE_C, solver="lbfgs", max_iter=5000,
        class_weight="balanced", random_state=RANDOM_STATE,
    )
    m.fit(Z.to_numpy(), y)
    return m


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"n": int(len(y)), "n_events": int(y.sum()),
           "base_rate": round(float(y.mean()), 4)}
    if y.sum() == 0 or y.sum() == len(y):
        return out | {"auc": None, "ap": None, "brier": None}
    out["auc"] = round(float(roc_auc_score(y, p)), 4)
    out["ap"] = round(float(average_precision_score(y, p)), 4)
    out["lift_over_base"] = round(float(average_precision_score(y, p) / y.mean()), 3)
    out["brier"] = round(float(brier_score_loss(y, np.clip(p, 0, 1))), 4)
    return out


# ------------------------------------------------------------------ validation

def leave_one_group_out(df: pd.DataFrame, feats: list[str],
                        group_col: str) -> pd.DataFrame:
    rows = []
    for g in sorted(df[group_col].dropna().unique()):
        tr, te = df[df[group_col] != g], df[df[group_col] == g]
        if len(te) == 0 or tr["y"].nunique() < 2:
            continue
        pre = Preprocessor(feats).fit(tr)
        m = fit_ridge(pre.transform(tr), tr["y"].to_numpy())
        p = m.predict_proba(pre.transform(te).to_numpy())[:, 1]
        cols = list(dict.fromkeys([group_col, "NGA", "Time", "y"]))
        rows.append(te[cols].assign(p=p, fold=g))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def time_blocked(df: pd.DataFrame, feats: list[str],
                 cutoffs: list[int]) -> list[dict]:
    res = []
    for cut in cutoffs:
        tr, te = df[df["Time"] < cut], df[df["Time"] >= cut]
        if len(te) < 40 or tr["y"].nunique() < 2 or te["y"].nunique() < 2:
            res.append({"cutoff": cut, "skipped": "too few events either side"})
            continue
        pre = Preprocessor(feats).fit(tr)
        m = fit_ridge(pre.transform(tr), tr["y"].to_numpy())
        p = m.predict_proba(pre.transform(te).to_numpy())[:, 1]
        res.append({"cutoff": cut, "n_train": len(tr)} | metrics(te["y"].to_numpy(), p))
    return res


def baselines(df: pd.DataFrame, cv: pd.DataFrame) -> dict:
    """Single-feature and constant comparators, scored on the same folds."""
    y = cv["y"].to_numpy()
    out = {"base_rate_constant": metrics(y, np.full(len(y), y.mean()))}
    merged = cv.merge(df[["NGA", "Time"] + ["cx_level", "internal_conflict",
                                            "brittleness", "marg_return_delta"]],
                      on=["NGA", "Time"], how="left")
    for c, sign in [("cx_level", +1), ("internal_conflict", +1),
                    ("brittleness", +1), ("marg_return_delta", -1)]:
        v = pd.to_numeric(merged[c], errors="coerce")
        v = v.fillna(v.median())
        out[f"single__{c}"] = metrics(y, sign * v.to_numpy())
    return out


def nested_comparison(df: pd.DataFrame, doc: pd.DataFrame,
                      feats: list[str]) -> pd.DataFrame:
    """Does the full model earn its complexity over simpler nested versions?

    A pleasingly on-topic question to ask of a model about diminishing returns
    to complexity. Each subset is scored on the same leave-one-region-out
    folds, so the comparison is like-for-like.
    """
    fam = doc.set_index("feature")["family"].to_dict()
    families = sorted({fam[f] for f in feats if f in fam})
    controls = [f for f in feats if fam.get(f, "").startswith("7")]

    subsets: dict[str, list[str]] = {
        "full (all 25)": feats,
        "complexity level alone": ["cx_level"],
        "level + controls": ["cx_level"] + controls,
        "everything except level": [f for f in feats if f != "cx_level"],
    }
    for fm in families:
        cols = [f for f in feats if fam.get(f) == fm]
        if cols:
            subsets[f"family: {fm}"] = cols
            if "cx_level" not in cols:
                subsets[f"level + {fm}"] = ["cx_level"] + cols

    rows = []
    for name, cols in subsets.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        cv = leave_one_group_out(df, cols, "NGA")
        if not len(cv) or cv["y"].nunique() < 2:
            continue
        m = metrics(cv["y"].to_numpy(), cv["p"].to_numpy())
        rows.append({"model": name, "n_features": len(cols),
                     "auc": m["auc"], "ap": m["ap"]})
    out = pd.DataFrame(rows).sort_values("auc", ascending=False)

    # Is the level effect an artefact of the label definition? A society near
    # the complexity floor cannot fall far enough to be labelled. Refit on the
    # upper half only, where every observation has room to collapse.
    hi = df[df["cx_level"] > df["cx_level"].median()]
    if hi["y"].sum() >= 10:
        for name, cols in [("full", feats), ("level alone", ["cx_level"])]:
            cols = [c for c in cols if c in hi.columns]
            cv = leave_one_group_out(hi, cols, "NGA")
            if len(cv) and cv["y"].nunique() > 1:
                m = metrics(cv["y"].to_numpy(), cv["p"].to_numpy())
                out = pd.concat([out, pd.DataFrame([{
                    "model": f"{name} — high-complexity half only",
                    "n_features": len(cols), "auc": m["auc"], "ap": m["ap"],
                }])], ignore_index=True)
    return out


def permutation_null(df: pd.DataFrame, feats: list[str], n: int) -> dict:
    """Shuffle labels *within* NGA, so geography and coding density are held fixed.

    Preprocessing is fitted once on the full sample here rather than per fold.
    That is legitimate — medians, means and sds never touch y — and it makes the
    null affordable: the alternative is 27 folds x n draws x two model fits.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    pre = Preprocessor(feats).fit(df)
    Z = pre.transform(df).to_numpy()
    groups = df["NGA"].to_numpy()
    y0 = df["y"].to_numpy()
    idx_by_group = {g: np.where(groups == g)[0] for g in np.unique(groups)}

    def one_draw(seed: int) -> float | None:
        r = np.random.default_rng(seed)
        y = y0.copy()
        for g, ix in idx_by_group.items():
            y[ix] = r.permutation(y0[ix])
        if len(np.unique(y)) < 2:
            return None
        p = np.zeros(len(y))
        for g, ix in idx_by_group.items():
            tr = np.setdiff1d(np.arange(len(y)), ix, assume_unique=False)
            if len(np.unique(y[tr])) < 2:
                continue
            m = fit_ridge(pd.DataFrame(Z[tr]), y[tr])
            p[ix] = m.predict_proba(Z[ix])[:, 1]
        return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None

    seeds = rng.integers(0, 2**31 - 1, size=n)
    try:
        from joblib import Parallel, delayed
        aucs = Parallel(n_jobs=2, backend="loky")(
            delayed(one_draw)(int(s)) for s in seeds)
    except Exception:
        aucs = [one_draw(int(s)) for s in seeds]
    aucs = [a for a in aucs if a is not None]

    if not aucs:
        return {}
    a = np.array(aucs)
    return {
        "n_draws": int(len(a)),
        "mean_auc": round(float(a.mean()), 4),
        "p95_auc": round(float(np.quantile(a, 0.95)), 4),
        "max_auc": round(float(a.max()), 4),
        "note": "preprocessing shared across folds (y-independent) for tractability",
    }


def cluster_bootstrap_coefs(df: pd.DataFrame, feats: list[str],
                            n: int) -> pd.DataFrame:
    """Resample whole NGAs, refit, collect coefficients."""
    rng = np.random.default_rng(RANDOM_STATE)
    ngas = df["NGA"].dropna().unique()
    draws = []
    for _ in range(n):
        pick = rng.choice(ngas, size=len(ngas), replace=True)
        boot = pd.concat([df[df["NGA"] == g] for g in pick], ignore_index=True)
        if boot["y"].nunique() < 2:
            continue
        pre = Preprocessor(feats).fit(boot)
        m = fit_ridge(pre.transform(boot), boot["y"].to_numpy())
        draws.append(pd.Series(m.coef_[0], index=pre.columns))
    if not draws:
        return pd.DataFrame()
    D = pd.DataFrame(draws)
    return pd.DataFrame({
        "coef_boot_mean": D.mean(),
        "ci_lo": D.quantile(0.025),
        "ci_hi": D.quantile(0.975),
        "p_sign_stable": D.apply(lambda s: max((s > 0).mean(), (s < 0).mean())),
    })


def cloglog_fit(Z: pd.DataFrame, y: np.ndarray) -> pd.Series | None:
    try:
        import statsmodels.api as sm
        X = sm.add_constant(Z.to_numpy(), has_constant="add")
        glm = sm.GLM(y, X, family=sm.families.Binomial(sm.families.links.CLogLog()))
        r = glm.fit(maxiter=200)
        return pd.Series(r.params[1:], index=Z.columns)
    except Exception as exc:
        print(f"  note: cloglog GLM did not converge ({exc}); "
              "reporting ridge coefficients only")
        return None


# ----------------------------------------------------------------------- plots

def make_plots(cv: pd.DataFrame, coefs: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("  note: matplotlib unavailable, skipping figures")
        return

    if len(cv) and cv["y"].nunique() > 1:
        fpr, tpr, _ = roc_curve(cv["y"], cv["p"])
        auc = roc_auc_score(cv["y"], cv["p"])
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, lw=2, label=f"leave-one-region-out (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], ls="--", c="0.6", lw=1, label="chance")
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title(f"Out-of-sample discrimination, {HORIZON}-year horizon")
        ax.legend(loc="lower right", frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURES / "roc_loro.png", dpi=150)
        plt.close(fig)

    if len(coefs):
        d = coefs.reindex(coefs["coef"].abs().sort_values().index).tail(18)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.barh(d.index, d["coef"], color=np.where(d["coef"] > 0, "#b2182b", "#2166ac"))
        if {"ci_lo", "ci_hi"}.issubset(d.columns):
            ax.errorbar(d["coef_boot_mean"], d.index,
                        xerr=[d["coef_boot_mean"] - d["ci_lo"],
                              d["ci_hi"] - d["coef_boot_mean"]],
                        fmt="none", ecolor="0.3", elinewidth=1, capsize=2)
        ax.axvline(0, c="0.3", lw=1)
        ax.set_xlabel("standardised coefficient (positive = raises collapse hazard)")
        ax.set_title("Leading indicators, NGA-clustered bootstrap CIs")
        fig.tight_layout()
        fig.savefig(FIGURES / "coefficients.png", dpi=150)
        plt.close(fig)
    print(f"  figures -> {FIGURES}")


# ------------------------------------------------------------------------ main

def main() -> int:
    df = pd.read_csv(require(PROCESSED / "features.csv",
                             "run: python3 pipeline/03_features.py"))
    doc = pd.read_csv(OUTPUTS / "feature_dictionary.csv")
    feats = [f for f in doc["feature"] if f in df.columns]

    y = df["y"].to_numpy()
    print(f"Risk set: {len(df):,} observations, {int(y.sum())} onsets, "
          f"{df['NGA'].nunique()} NGAs, {len(feats)} features")
    if y.sum() < 20:
        print("  WARNING: fewer than 20 events. Every estimate below is fragile; "
              "treat the ranking as ordinal at best.")

    # --- in-sample fit for interpretation -----------------------------------
    pre = Preprocessor(feats).fit(df)
    Z = pre.transform(df)
    ridge = fit_ridge(Z, y)

    coefs = pd.DataFrame({"coef": pd.Series(ridge.coef_[0], index=pre.columns)})
    cl = cloglog_fit(Z, y)
    if cl is not None:
        coefs["cloglog_coef"] = cl
        coefs["hazard_ratio_per_sd"] = np.exp(cl)

    print(f"Bootstrapping coefficients ({N_BOOT} NGA-clustered draws)")
    boot = cluster_bootstrap_coefs(df, feats, N_BOOT)
    if len(boot):
        coefs = coefs.join(boot)

    coefs = coefs.sort_values("coef", key=lambda s: s.abs(), ascending=False)
    coefs.index.name = "feature"
    coefs = coefs.join(doc.set_index("feature")[["family", "description"]])
    write_table(coefs.reset_index(), OUTPUTS / "model_coefficients.csv")

    # --- validation -----------------------------------------------------------
    print("Leave-one-region-out CV")
    cv = leave_one_group_out(df, feats, "NGA")
    loro = metrics(cv["y"].to_numpy(), cv["p"].to_numpy()) if len(cv) else {}
    print(f"  AUC {loro.get('auc')}  AP {loro.get('ap')} "
          f"(base rate {loro.get('base_rate')})")

    print("Time-blocked CV")
    tb = time_blocked(df, feats, [-500, 0, 500, 1000, 1500])
    for r in tb:
        if "auc" in r:
            print(f"  train < {r['cutoff']:>5}: AUC {r['auc']}  (n_test {r['n']})")

    print(f"Permutation null ({N_PERM} draws)")
    perm = permutation_null(df, feats, N_PERM)
    if perm:
        print(f"  shuffled-label AUC: mean {perm['mean_auc']}, "
              f"95th pct {perm['p95_auc']}, max {perm['max_auc']}")
        if loro.get("auc") is not None:
            beats = loro["auc"] > perm["p95_auc"]
            print(f"  observed AUC {'clears' if beats else 'DOES NOT clear'} "
                  "the 95th percentile of the null")

    base = baselines(df, cv) if len(cv) else {}
    for k, v in base.items():
        if v.get("auc") is not None:
            print(f"  baseline {k:<28} AUC {v['auc']}")

    print("\nNested model comparison (same folds)")
    nested = nested_comparison(df, doc, feats)
    for _, r in nested.iterrows():
        print(f"  {r['model']:<38} {int(r['n_features']):>2}f  AUC {r['auc']}")
    write_table(nested, OUTPUTS / "nested_model_comparison.csv")

    validation = {
        "horizon_years": HORIZON,
        "n_observations": int(len(df)),
        "n_events": int(y.sum()),
        "n_regions": int(df["NGA"].nunique()),
        "leave_one_region_out": loro,
        "time_blocked": tb,
        "permutation_null": perm,
        "baselines": base,
        "nested_comparison": nested.to_dict("records"),
        "beats_permutation_p95": (
            bool(loro.get("auc", 0) > perm.get("p95_auc", 1)) if perm and loro else None
        ),
        "beats_best_single_feature": (
            bool(loro.get("auc", 0) > max(
                (v.get("auc") or 0) for v in base.values()))
            if base and loro else None
        ),
    }
    write_json(validation, OUTPUTS / "model_validation.json")
    if len(cv):
        write_table(cv, OUTPUTS / "cv_predictions.csv")

    # --- model card: everything 05 needs, no pickles -------------------------
    card = {
        "created": pd.Timestamp.utcnow().isoformat(),
        "spec": "discrete-time survival, ridge logistic (prediction) / "
                "cloglog GLM (inference)",
        "horizon_years": HORIZON,
        "ridge_C": RIDGE_C,
        "intercept": float(ridge.intercept_[0]),
        "coefficients": {c: float(v) for c, v in
                         zip(pre.columns, ridge.coef_[0])},
        "preprocessor": pre.to_dict(),
        "validation_summary": {
            "loro_auc": loro.get("auc"),
            "permutation_p95_auc": perm.get("p95_auc") if perm else None,
        },
        "caveat": (
            "class_weight='balanced' means predicted probabilities are not "
            "calibrated to the true base rate. Use the scores for ranking, "
            "not as absolute probabilities of collapse."
        ),
    }
    write_json(card, OUTPUTS / "model_card.json")

    # --- second card: mechanism-only ------------------------------------------
    # The level family is the strongest historical predictor and the least
    # transferable one: every modern state sits above the top of the Seshat
    # complexity range, so applying a level coefficient to them is extrapolation
    # dressed as inference. Fit a card without it (and without the coding-density
    # controls, which have no modern counterpart) so step 05 can rank on
    # mechanism rather than on scale.
    fam = doc.set_index("feature")["family"].to_dict()
    mech = [f for f in feats
            if not fam.get(f, "").startswith(("1 level", "7 control"))]
    pre_m = Preprocessor(mech).fit(df)
    ridge_m = fit_ridge(pre_m.transform(df), y)
    cv_m = leave_one_group_out(df, mech, "NGA")
    auc_m = (metrics(cv_m["y"].to_numpy(), cv_m["p"].to_numpy())["auc"]
             if len(cv_m) else None)
    print(f"  mechanism-only model ({len(mech)} features): LORO AUC {auc_m}")
    write_json({
        "spec": "as model_card.json but excluding the level and control families",
        "rationale": "modern states lie outside the historical complexity range; "
                     "ranking them on level is extrapolation, not transfer",
        "horizon_years": HORIZON,
        "intercept": float(ridge_m.intercept_[0]),
        "coefficients": {c: float(v) for c, v in
                         zip(pre_m.columns, ridge_m.coef_[0])},
        "preprocessor": pre_m.to_dict(),
        "loro_auc": auc_m,
    }, OUTPUTS / "model_card_mechanism.json")

    # --- third card: the one actually used for the modern transfer -------------
    # Fitting on the whole Seshat range teaches the model "complex societies
    # lose complexity", which is true, partly definitional, and useless for
    # ranking modern states -- applied naively it puts Denmark above Syria,
    # because Syria scores low on every complexity-investment indicator and the
    # model reads that as safety. Modern states all sit at the top of the
    # historical complexity distribution, so the honest comparison set is the
    # top half of the historical risk set, with level itself excluded.
    hi = df[df["cx_level"] > df["cx_level"].median()].copy()
    # Residualise here, at fit time, so the coefficients mean the same thing
    # they will be asked to mean in step 05.
    hi_r = residualise_on_level(hi, mech)
    pre_t = Preprocessor(mech).fit(hi_r)
    ridge_t = fit_ridge(pre_t.transform(hi_r), hi_r["y"].to_numpy())
    cv_t = leave_one_group_out(hi_r, mech, "NGA")
    auc_t = (metrics(cv_t["y"].to_numpy(), cv_t["p"].to_numpy())["auc"]
             if len(cv_t) else None)
    cv_t_raw = leave_one_group_out(hi, mech, "NGA")
    auc_t_raw = (metrics(cv_t_raw["y"].to_numpy(), cv_t_raw["p"].to_numpy())["auc"]
                 if len(cv_t_raw) else None)
    boot_t = cluster_bootstrap_coefs(hi_r, mech, 200)
    print(f"  transfer model (high-complexity half, level-residualised, "
          f"{len(mech)} features, n={len(hi)}, {int(hi['y'].sum())} events): "
          f"LORO AUC {auc_t}  (unresidualised {auc_t_raw})")
    if len(boot_t):
        write_table(boot_t.reset_index().rename(columns={"index": "feature"}),
                    OUTPUTS / "transfer_model_coefficients.csv")
    write_json({
        "spec": "mechanism features, residualised on complexity level, fitted "
                "on the high-complexity half of the historical risk set",
        "rationale": "modern states occupy the top of the complexity "
                     "distribution; this is the only subsample they resemble. "
                     "Residualising at fit time means these coefficients are "
                     "already conditional on level, matching how step 05 "
                     "applies them.",
        "residualised_on_level": True,
        "loro_auc_unresidualised": auc_t_raw,
        "n_train": int(len(hi)),
        "n_events": int(hi["y"].sum()),
        "horizon_years": HORIZON,
        "intercept": float(ridge_t.intercept_[0]),
        "coefficients": {c: float(v) for c, v in
                         zip(pre_t.columns, ridge_t.coef_[0])},
        "preprocessor": pre_t.to_dict(),
        "loro_auc": auc_t,
    }, OUTPUTS / "model_card_transfer.json")

    make_plots(cv, coefs)

    print("\nTop indicators by |coefficient|:")
    for f, r in coefs.head(8).iterrows():
        direction = "raises" if r["coef"] > 0 else "lowers"
        ci = ""
        if "ci_lo" in coefs.columns and np.isfinite(r.get("ci_lo", np.nan)):
            ci = f"  [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
        print(f"  {f:<22} {r['coef']:+.3f}{ci}   {direction} hazard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
