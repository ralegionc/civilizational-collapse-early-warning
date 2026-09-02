"""Shared paths, constants and small utilities for the collapse-predictor pipeline."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
OUTPUTS = REPO_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

for _d in (INTERIM, PROCESSED, OUTPUTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SESHAT_XLSX = RAW / "seshat" / "Equinox_on_GitHub_June9_2022.xlsx"
CRISIS_CSV = RAW / "seshat" / "CrisisConsequencesData_NavigatingPolycrisis_2023.03.csv"

# --- modelling constants -----------------------------------------------------
# The Seshat time series is on a strict 100-year grid.
STEP = 100

# Prediction horizon: does a collapse *begin* within L years after the
# observation? 200 years = two steps, which is the "decades before" question
# asked at century resolution.
HORIZON = 200

# Trailing window over which rates of change / marginal returns are computed.
WINDOW = 300

# Complexity is split into what Tainter treats as the *investment* in
# sociopolitical complexity versus the *return* on it. Keeping these separate is
# the whole point of the exercise; do not collapse them into one index.
INVESTMENT_VARS = ["Hier", "Gov", "Infra", "Info", "Money"]
BENEFIT_VARS = ["Pop", "Terr", "Cap"]  # already log10 in Seshat

INTERNAL_CONFLICT_VARS = [
    "InternalW", "IntraElitW", "PopUprising", "MilRevolt", "SepRebellion",
]
EXTERNAL_CONFLICT_VARS = ["ExternalW", "EthnicW", "CivBarbW", "StepFrontW"]


# --- utilities ---------------------------------------------------------------

def coerce_numeric(s: pd.Series) -> pd.Series:
    """Seshat mixes numbers with codes like 'U.susp', 'unknown', 'suspected'.

    Anything non-numeric becomes NaN rather than silently poisoning a mean.
    """
    if s.dtype.kind in "if":
        return s
    return pd.to_numeric(
        s.astype(str)
        .str.strip()
        .replace(
            {
                "": np.nan, "NA": np.nan, "nan": np.nan, "None": np.nan,
                "unknown": np.nan, "suspected": np.nan,
                "U.susp": np.nan, "U": np.nan, "susp": np.nan,
            }
        ),
        errors="coerce",
    )


def minmax(s: pd.Series) -> pd.Series:
    """Scale to [0, 1] using observed range; constant series -> 0.5."""
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.where(s.notna(), 0.5, np.nan), index=s.index)
    return (s - lo) / (hi - lo)


def zscore(s: pd.Series) -> pd.Series:
    mu, sd = s.mean(), s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.where(s.notna(), 0.0, np.nan), index=s.index)
    return (s - mu) / sd


def safe_ratio(num: pd.Series, den: pd.Series, floor: float = 1e-3) -> pd.Series:
    """Ratio that does not explode when the denominator approaches zero.

    Marginal return is Δbenefit / Δinvestment, and Δinvestment genuinely does go
    to zero in stagnant periods. Flooring the magnitude keeps the sign but caps
    the blow-up; the companion `stagnation` feature carries the "denominator was
    ~0" information explicitly so it is not lost.
    """
    d = den.copy()
    small = d.abs() < floor
    d = d.where(~small, np.sign(d.where(d != 0, 1.0)) * floor)
    return num / d


def normalise_name(x: str) -> str:
    """Aggressive normalisation for fuzzy matching polity names across sources."""
    if not isinstance(x, str):
        return ""
    x = unicodedata.normalize("NFKD", x)
    x = "".join(c for c in x if not unicodedata.combining(c))
    x = x.lower()
    x = re.sub(r"[^a-z0-9 ]+", " ", x)
    # Strip words that carry no discriminating power between polities.
    stop = {
        "the", "of", "empire", "kingdom", "dynasty", "period", "state",
        "republic", "principality", "early", "late", "middle", "classic",
        "and", "era", "phase",
    }
    toks = [t for t in x.split() if t and t not in stop]
    return " ".join(toks)


def token_overlap(a: str, b: str) -> float:
    """Jaccard overlap of normalised name tokens."""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def write_table(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    print(f"  wrote {path.relative_to(REPO_ROOT)}  ({len(df):,} rows, {df.shape[1]} cols)")
    return path


def write_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")
    print(f"  wrote {path.relative_to(REPO_ROOT)}")
    return path


def require(path: Path, hint: str = "") -> Path:
    if not path.exists():
        msg = f"missing input: {path}"
        if hint:
            msg += f"\n  -> {hint}"
        raise SystemExit(msg)
    return path
