# Data reconnaissance — verified findings (session 1)

Everything below was **empirically tested**, not assumed. Keep this file; it saves a lot of re-probing.

## Sandbox network reality

The Linux sandbox has an allowlist, not open internet.

| Host | Reachable from `curl` | Notes |
|---|---|---|
| `pypi.org`, `files.pythonhosted.org` | ✅ 200 | `pip install` works (use `--break-system-packages`) |
| `github.com` | ✅ 200 | **`git clone` works** — this is the main data pipe |
| `raw.githubusercontent.com` | ❌ 000 | blocked, so no raw-file curl |
| `zenodo.org` | ❌ 000 | Seshat's Zenodo DOI unreachable |
| `api.worldbank.org` | ❌ 000 | unreachable from shell |
| `ourworldindata.org` | ❌ 000 | |

The `web_fetch` tool *can* reach the World Bank API (incl. the compact `format=jsonstat`),
but large payloads get spilled to a Windows-side file that the sandbox cannot mount, so bulk
ingestion has to go through `git clone`.

**Rule: all bulk data acquisition = `git clone` from github.com.**

## Datasets located and schema-verified

### 1. Seshat — historical layer (the core)

```
git clone --depth 1 https://github.com/datasets/seshat.git
```

Contains:

- **`Equinox_on_GitHub_June9_2022.xlsx`** (4.7 MB, 13 sheets). Key sheets:
  - `TSDat123` — **1,494 rows x 168 cols**. The polity-century time series.
    Columns include `NGA, PolID, Time, PropCoded`, the nine complexity variables
    (`PolPop, PolTerr, CapPop, AdmLev, MilLev, ReligLev, SettlHier, ...`),
    ~80 military-technology and fortification variables, warfare variables
    (`ExternalW, InternalW, IntraElitW, PopUprising, MilRevolt, SepRebellion, EthnicW`),
    atrocity variables (`Sack, Enslavement, TargMassacre, Extermination, SettlDestr`),
    and moralising-religion variables.
  - `ImpSCDat` — 1,494 x 13. **Imputed** social-complexity aggregates:
    `Pop, Terr, Cap, Hier, Gov, Infra, Info, Money`. This is the clean modelling input.
  - `AggrSCWarAgriRelig` — 1,494 x 28. Adds `Agri` (agricultural productivity), `MSP`,
    `Metal, Project, Weapon, Animal, Armor, Defense, Cavalry, Iron`, `PropCoded`.
  - `SPC_MilTech` — 1,494 x 7. `SPC` = first principal component of social complexity
    (Turchin et al. 2018), plus `MilTech`. **`SPC` is the natural collapse metric.**
  - `Polities` — 444 rows: `NGA, PolName, PolID, Start, End, World Region, Complexity,
    Language, Genus, Family`.
  - `NGAs` — 35 Natural Geographic Areas with lat/lon and modern country.
  - `Scale_MI` / `Class_MI` — 29,880 rows each: multiple-imputation draws for
    Pop/Terr/Cap. **Use these for uncertainty propagation, not point estimates.**
- **`CrisisConsequencesData_NavigatingPolycrisis_2023.03.csv`** — 168 crisis cases from
  Seshat CrisisDB. Columns: `Polity.Name, Polity.Date.From, Polity.Date.To, Crisis.Case,
  Crisis.Period, decline, collapse, epidemic, downw.mob, extermination, uprising,
  civil.war, century.plus, fragmentation, capital, conquest, assassin, depose, Severity,
  Notes, References`. Values are `0/1` or `U.susp` (unknown/suspected).
  **This is the external validation set for endogenously-derived collapse labels.**
- `agri_dataset.07.2020.csv`, `axial_dataset.05.2018.csv`, `mr_dataset.04.2021.csv`
  (moralising religion, 348 polity rows with `MSP`, `MSP_sum`).

Also mirrored at `https://github.com/seshatdb/Equinox_Data.git` (xlsx only).

Licence: CC BY-NC-SA. Cite Seshat Databank / Equinox2020 release.

### 2. World Development Indicators — contemporary layer

```
git clone --depth 1 https://github.com/datasets/world-development-indicators.git
```

**325 indicators**, one directory each: `indicators/<lowercase.code>/data.csv`.
Last updated **2026-07-01** by a GitHub Action, so it is current.
Use `--filter=blob:none --no-checkout` then sparse-checkout only the needed indicator dirs.

Indicators confirmed present that map onto Tainter/Turchin constructs:

- *Complexity investment / fiscal strain*: `gc.xpn.totl.gd.zs`, `gc.tax.totl.gd.zs`,
  `gc.rev.xgrt.gd.zs`, `gc.dod.totl.gd.zs`, `gc.nld.totl.gd.zs`, `dt.tds.dect.ex.zs`,
  `dt.dod.dect.gn.zs`, `ms.mil.xpnd.gd.zs`
- *Energy return / throughput*: `eg.use.pcap.kg.oe`, `eg.gdp.puse.ko.pp.kd`,
  `eg.imp.cons.zs`, `eg.fec.rnew.zs`, `eg.elc.accs.zs`
- *Marginal returns on knowledge investment*: `gb.xpd.rsdv.gd.zs`, `sp.pop.scie.rd.p6`,
  against `ny.gdp.pcap.kd.zg`
- *Elite overproduction*: `se.ter.enrr`, `se.xpd.tert.pc.zs`, `sl.uem.1524.ma.zs`,
  `sl.uem.1524.fe.zs`, `sl.uem.totl.zs`
- *Popular immiseration*: `si.pov.gini`, `si.dst.10th.10`, `si.dst.frst.20`,
  `sp.dyn.le00.in`, `sh.dth.ncom.zs`, `fp.cpi.totl.zg`
- *Brittleness / over-optimisation*: `ne.imp.gnfs.zs`, `ne.exp.gnfs.zs`,
  `tx.val.fuel.zs.un`, `tx.val.mmtl.zs.un`, `fs.ast.prvt.gd.zs`, `en.urb.lcty.ur.zs`,
  `ag.lnd.arbl.ha.pc`, `er.h2o.fwtl.zs`
- *Adaptive capacity*: `ne.gdi.totl.zs`, `ny.adj.svng.gn.zs`, `it.net.bbnd.p2`
- *Demographic / conflict stress*: `sp.pop.dpnd`, `sp.pop.grow`, `sp.pop.65up.to.zs`,
  `sp.dyn.tfrt.in`, `sm.pop.netm`, `sm.pop.refg.or`, `vc.ihr.psrc.p5`

Note: the Worldwide Governance Indicators (`ge.est`, `cc.est`, `pv.est`, ...) are **not**
in this repo. Use V-Dem instead — it is better for the constructs we need anyway.

### 3. V-Dem — state capacity, legitimacy, polarisation

```
git clone --depth 1 https://github.com/vdeminstitute/vdemdata.git
# data/vdem.RData  (33.8 MB), data/vparty.RData (3.4 MB), data/codebook.RData
```

Read with `pyreadr`.

⚠️ **Memory hazard**: the sandbox has ~3.9 GB RAM and `pyreadr.read_r()` on the full
`vdem.RData` (~27k rows x ~4.6k columns) gets OOM-killed. Options:
1. Run the read in a subprocess with a hard column subset applied immediately, or
2. Prefer `vparty.RData` plus a slimmer V-Dem mirror, or
3. Convert once on a machine with more RAM and cache the slim CSV in the repo.

Target V-Dem variables: `v2x_polyarchy, v2x_libdem, v2x_corr, v2x_rule, v2clrspct`
(rigorous & impartial public administration), `v2stfisccap` (fiscal capacity),
`v2svstterr` (state authority over territory), `v2cacamps` (political polarisation),
`v2xcs_ccsi` (civil society), `v2x_neopat` (neopatrimonialism), `v2caviol`.

## ⚠️ Incident — sandbox wedged at end of session 1

Attempting `fallocate -l 6G /tmp/swapf` to work around the V-Dem OOM filled the sandbox
disk and wedged the workspace ("no space left on device" on every subsequent shell call).
**Do not create swap files in this sandbox.** A session restart clears `/tmp`, so the
damage is not persistent — but everything cloned into `/tmp` is lost and must be re-cloned.

## Design decided before the interruption

**Outcome variable.** Do not take collapse as exogenously given. Define it in Tainter's own
terms — "a rapid, significant loss of an established level of sociopolitical complexity" —
as a drop in `SPC` exceeding a threshold within a 100–200 year window, computed per NGA
from `SPC_MilTech`. Then **validate those endogenous labels against the 168 expert-coded
CrisisDB cases** (`collapse`, `fragmentation`, `decline`). Agreement rate becomes a
reported diagnostic, not an assumption.

**Predictors.** All lagged 100–300 years so nothing contemporaneous with the collapse
window enters the model. Feature families:

1. Complexity level (`SPC`) and its trailing rate of change.
2. Marginal return on complexity: Δ(benefit: `Pop`, `Cap`, `Agri`) / Δ(investment:
   `Hier + Gov + Infra + Info + Money`) over trailing windows; the *second difference*
   is the Tainter signal.
3. Over-optimisation: saturation of complexity subcomponents (proximity to ceiling),
   variance compression across subcomponents, specialisation intensity.
4. Adaptive capacity loss: stagnation of `SPC` at a high level, no new institutional
   adoptions in `Info`/`Money`/`Infra` over the trailing window.
5. Overextension: `Terr` relative to `Info`/`Infra` (communication cost per unit
   territory); `MilTech` and army size relative to `Pop`.
6. Internal conflict, lagged: `InternalW, IntraElitW, PopUprising, MilRevolt,
   SepRebellion`.
7. Polity age / time since last major reorganisation.

**Model.** Discrete-time survival (complementary log-log) on polity-century observations,
with regularisation and NGA-clustered standard errors. Uncertainty propagated through the
`Scale_MI` / `Class_MI` multiple imputations.

**Validation.** Time-blocked CV, leave-one-region-out (the 35 NGAs give real geographic
holdout), AUC against base-rate and naive-persistence baselines, permutation tests.
Report where it fails, especially on the Old World / New World split.

**Contemporary transfer.** Harmonise modern indicators to the same seven construct scores
via z-scores within construct, then apply the fitted hazard coefficients. The honest
framing is *structural fragility relative to historical collapse precursors*, with wide
intervals — not prophecy. The construct-validity gap between "Info" in a Bronze Age polity
and broadband penetration is the single biggest limitation and must be stated plainly.
