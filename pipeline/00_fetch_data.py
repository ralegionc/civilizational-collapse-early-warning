#!/usr/bin/env python3
"""
Step 00 — acquire all raw data.

The sandbox can only reach pypi and github.com, so every source is fetched by
`git clone`. See NOTES_data_recon.md for the reachability test results.

Usage:  python3 pipeline/00_fetch_data.py [--cache-dir /tmp/ccp_raw]

Writes a manifest to data/raw/MANIFEST.json recording commit SHAs, so a run is
reproducible against a specific upstream state.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path(os.environ.get("CCP_CACHE", "/tmp/ccp_raw"))
RAW_DIR = REPO_ROOT / "data" / "raw"

SESHAT_REPO = "https://github.com/datasets/seshat.git"
WDI_REPO = "https://github.com/datasets/world-development-indicators.git"
VDEM_REPO = "https://github.com/vdeminstitute/vdemdata.git"

# Files we actually consume out of the Seshat repo.
SESHAT_FILES = [
    "Equinox_on_GitHub_June9_2022.xlsx",
    "CrisisConsequencesData_NavigatingPolycrisis_2023.03.csv",
    "agri_dataset.07.2020.csv",
    "mr_dataset.04.2021.csv",
    "axial_dataset.05.2018.csv",
]

# WDI indicator codes, grouped by the Tainter/Turchin construct each one serves.
# Lowercase — that is how the upstream repo names its directories.
WDI_INDICATORS: dict[str, list[str]] = {
    "complexity_investment": [
        "gc.xpn.totl.gd.zs",      # general govt expense, % GDP
        "gc.tax.totl.gd.zs",      # tax revenue, % GDP
        "gc.rev.xgrt.gd.zs",      # revenue excl. grants, % GDP
        "ms.mil.xpnd.gd.zs",      # military expenditure, % GDP
        "se.xpd.totl.gd.zs",      # education expenditure, % GDP
        "gb.xpd.rsdv.gd.zs",      # R&D expenditure, % GDP
        "sp.pop.scie.rd.p6",      # researchers per million
    ],
    "fiscal_strain": [
        "gc.dod.totl.gd.zs",      # central govt debt, % GDP
        "gc.nld.totl.gd.zs",      # net lending / borrowing, % GDP
        "dt.dod.dect.gn.zs",      # external debt stock, % GNI
        "dt.tds.dect.ex.zs",      # debt service, % exports
        "fp.cpi.totl.zg",         # inflation
    ],
    "energy_return": [
        "eg.use.pcap.kg.oe",      # energy use per capita
        "eg.gdp.puse.ko.pp.kd",   # GDP per unit of energy use
        "eg.imp.cons.zs",         # net energy imports, % of use
        "eg.fec.rnew.zs",         # renewables share
        "eg.elc.accs.zs",         # electricity access
    ],
    "elite_overproduction": [
        "se.ter.enrr",            # tertiary enrolment, gross %
        "se.xpd.tert.pc.zs",      # spend per tertiary student
        "sl.uem.1524.ma.zs",      # youth unemployment, male
        "sl.uem.1524.fe.zs",      # youth unemployment, female
        "sl.uem.totl.zs",         # total unemployment
    ],
    "immiseration": [
        "si.pov.gini",
        "si.dst.10th.10",         # income share, top 10%
        "si.dst.frst.20",         # income share, bottom 20%
        "sp.dyn.le00.in",         # life expectancy (reversals matter)
        "sh.dth.ncom.zs",         # deaths from non-communicable disease
        "si.pov.dday",            # poverty headcount
    ],
    "brittleness": [
        "ne.imp.gnfs.zs",         # imports, % GDP
        "ne.exp.gnfs.zs",         # exports, % GDP
        "tx.val.fuel.zs.un",      # fuel share of merchandise exports
        "tx.val.mmtl.zs.un",      # ore & metal share of exports
        "fs.ast.prvt.gd.zs",      # domestic credit to private sector, % GDP
        "en.urb.lcty.ur.zs",      # largest city as % of urban population
        "ag.lnd.arbl.ha.pc",      # arable land per capita
        "er.h2o.fwtl.zs",         # freshwater withdrawal, % of resources
    ],
    "adaptive_capacity": [
        "ne.gdi.totl.zs",         # gross capital formation, % GDP
        "ny.adj.svng.gn.zs",      # adjusted net savings, % GNI
        "it.net.bbnd.p2",         # fixed broadband per 100
        "it.cel.sets.p2",         # mobile subscriptions per 100
    ],
    # V-Dem could not be loaded in a 4 GB sandbox and no usable CSV mirror
    # exists (see NOTES_data_recon.md), so state capacity is measured the way
    # historical-state-capacity researchers measure it when survey indices are
    # unavailable: by legibility and extraction. Registration completeness and
    # statistical capacity are how well the state can *see* its population;
    # tax take is how much it can actually extract.
    "state_capacity": [
        "sp.reg.brth.zs",         # completeness of birth registration
        "sp.reg.dths.zs",         # completeness of death registration
        "iq.sci.ovrl",            # statistical capacity, overall score
        "gc.tax.totl.gd.zs",      # tax revenue, % GDP
        "eg.elc.accs.zs",         # electricity access as infrastructural reach
    ],
    "subsistence_base": [
        "ag.prd.food.xd",         # food production index
        "ag.yld.crel.kg",         # cereal yield, kg/ha
        "ag.lnd.arbl.zs",         # arable land, % of land area
        "sh.sta.stnt.zs",         # stunting prevalence
    ],
    "stress_and_conflict": [
        "sp.pop.dpnd",            # age dependency ratio
        "sp.pop.grow",
        "sp.pop.65up.to.zs",
        "sp.dyn.tfrt.in",
        "sm.pop.netm",            # net migration
        "sm.pop.refg.or",         # refugees originating from country
        "vc.ihr.psrc.p5",         # intentional homicide per 100k
    ],
    "scale": [
        "sp.pop.totl",
        "ny.gdp.mktp.cd",
        "ny.gdp.pcap.pp.cd",
        "ny.gdp.pcap.kd.zg",
        "sp.urb.totl.in.zs",
    ],
}

# V-Dem columns to retain. The full frame is ~4.6k columns and OOM-kills a 4 GB
# sandbox, so 02_slim_vdem.py must project to these immediately on load.
VDEM_KEEP = [
    "country_name", "country_text_id", "year",
    "v2x_polyarchy", "v2x_libdem", "v2x_egaldem",
    "v2x_corr", "v2x_execorr", "v2x_pubcorr",
    "v2x_rule", "v2clrspct",      # rigorous & impartial public administration
    "v2stfisccap",                # state fiscal capacity
    "v2svstterr",                 # state authority over territory
    "v2cacamps",                  # political polarisation
    "v2caviol",                   # political violence
    "v2xcs_ccsi",                 # core civil society index
    "v2x_neopat",                 # neopatrimonial rule
    "v2xnp_regcorr",
    "e_gdppc", "e_pop",
]


def run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, timeout=900
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}"
        )
    return proc.stdout.strip()


def head_sha(repo_dir: Path) -> str:
    return run(["git", "rev-parse", "HEAD"], cwd=repo_dir)


def shallow_clone(url: str, dest: Path, sparse: bool = False) -> Path:
    if dest.exists():
        print(f"  [cached] {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"]
    if sparse:
        cmd += ["--filter=blob:none", "--sparse"]
    cmd += [url, str(dest)]
    print(f"  [clone ] {url} -> {dest}")
    run(cmd)
    return dest


def fetch_seshat(cache: Path) -> dict:
    print("Seshat (historical layer)")
    repo = shallow_clone(SESHAT_REPO, cache / "seshat")
    out = RAW_DIR / "seshat"
    out.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SESHAT_FILES:
        src = repo / name
        if not src.exists():
            print(f"  [WARN  ] missing upstream file: {name}")
            continue
        shutil.copy2(src, out / name)
        copied.append(name)
    return {"repo": SESHAT_REPO, "commit": head_sha(repo), "files": copied}


def fetch_wdi(cache: Path) -> dict:
    print("World Development Indicators (contemporary layer)")
    repo = shallow_clone(WDI_REPO, cache / "wdi", sparse=True)
    codes = sorted({c for group in WDI_INDICATORS.values() for c in group})
    run(["git", "sparse-checkout", "set"] + [f"indicators/{c}" for c in codes], cwd=repo)

    out = RAW_DIR / "wdi"
    out.mkdir(parents=True, exist_ok=True)
    got, missing = [], []
    for code in codes:
        src = repo / "indicators" / code / "data.csv"
        if src.exists():
            shutil.copy2(src, out / f"{code}.csv")
            got.append(code)
        else:
            missing.append(code)
    if missing:
        print(f"  [WARN  ] {len(missing)} indicator(s) absent upstream: {missing}")
    print(f"  [ok    ] {len(got)}/{len(codes)} indicators")

    (out / "_construct_map.json").write_text(
        json.dumps(WDI_INDICATORS, indent=2), encoding="utf-8"
    )
    return {
        "repo": WDI_REPO,
        "commit": head_sha(repo),
        "indicators_fetched": got,
        "indicators_missing": missing,
    }


def fetch_vdem(cache: Path) -> dict:
    print("V-Dem (state capacity / legitimacy)")
    repo = shallow_clone(VDEM_REPO, cache / "vdem")
    out = RAW_DIR / "vdem"
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name in ("vdem.RData", "vparty.RData", "codebook.RData"):
        src = repo / "data" / name
        if src.exists():
            # vdem.RData is 34 MB; keep it in the cache and symlink rather than
            # duplicating it into the repo tree.
            target = out / name
            if not target.exists():
                try:
                    target.symlink_to(src.resolve())
                except OSError:
                    shutil.copy2(src, target)
            files.append(name)
    (out / "_keep_columns.json").write_text(
        json.dumps(VDEM_KEEP, indent=2), encoding="utf-8"
    )
    print("  [note  ] full vdem.RData OOM-kills a 4 GB sandbox; project to")
    print("           _keep_columns.json inside the loading subprocess.")
    return {"repo": VDEM_REPO, "commit": head_sha(repo), "files": files}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["seshat", "wdi", "vdem"])
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cache_dir": str(args.cache_dir),
        "sources": {},
    }

    steps = [("seshat", fetch_seshat), ("wdi", fetch_wdi), ("vdem", fetch_vdem)]
    for name, fn in steps:
        if name in args.skip:
            print(f"{name}: skipped")
            continue
        try:
            manifest["sources"][name] = fn(args.cache_dir)
        except Exception as exc:  # keep going; partial data is still useful
            print(f"  [ERROR ] {name}: {exc}", file=sys.stderr)
            manifest["sources"][name] = {"error": str(exc)}

    (RAW_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nManifest -> {RAW_DIR / 'MANIFEST.json'}")

    failed = [k for k, v in manifest["sources"].items() if "error" in v]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
