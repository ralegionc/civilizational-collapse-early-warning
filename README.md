# Civilizational collapse early warning

An attempt to do the thing Tainter's argument implies but nobody quite does: take
"declining marginal returns on complexity" seriously enough to *measure* it on real
historical societies, fit a survival model to it, and then see what happens when you point
the fitted model at the present.

The output is a ranked list of contemporary states. It should be read with the
scepticism the method deserves, and the pipeline is built to make that scepticism easy —
every step writes out the evidence against itself alongside the result.

**Start with [`FINDINGS.md`](FINDINGS.md)** — the full methods and results write-up — or open
`outputs/collapse_fragility_ranking.xlsx` for the ranking itself.

## Headline results

**The result is negative, and the negative result is the finding.**

At first the model looks strong: **leave-one-region-out AUC 0.813** across 35 folds against
a permutation null topping out at 0.621. Then:

1. **A single variable beats the whole apparatus.** Complexity level alone scores AUC 0.855;
   all 25 engineered indicators together score 0.813. A model of diminishing returns to
   complexity, exhibiting diminishing returns to complexity.
2. **A mechanism-free null reproduces most of it.** Random walks whose step size depends on
   complexity and nothing else reach **AUC 0.781**, with a maximum of 0.849 over 55 draws
   against the observed 0.855. About 79% of the gap between chance and the headline number is
   manufactured by the definitional coupling between complexity and collapse.
3. **Conditional on complexity, the mechanism indicators predict nothing.** Residualising at
   fit time — the correct specification — drops out-of-sample AUC to **0.599**, below the
   permutation null.
4. **The contemporary transfer does not hold.** Fitted and theory-weighted rankings of the
   same countries on the same constructs correlate **0.144**.

5. **On a genuinely independent outcome, the mechanisms predict nothing.** Tested against
   169 historian-coded crisis episodes — fragmentation, elite downward mobility, mass
   killing, ordinal severity, none of which touches the complexity index — the mechanism
   features land **at or below chance** (AUC 0.494 and 0.412), with permutation p-values of
   0.63 and 1.00.

Collapse in the Seshat record is predictable mainly because collapse *is* loss of complexity
and only complex societies have complexity to lose. Tainter's mechanisms, operationalised as
faithfully as this data allows, carry no detectable independent signal. The ranked list
exists and is reported, but it rests on coefficients that fail their own validation.

**One positive result survives, and survives being attacked.** Complexity level alone
predicts crisis *severity* at AUC **0.732** against that independent outcome. The obvious
objection — that big, well-documented societies leave more evidence of catastrophe — fails:
coding density predicts severity at R² 0.002 and AUC 0.521, and the effect holds **within
regions** under fixed effects, using only variation as a single region rises and falls over
its own history (+0.717 severity points per sd, region-clustered t = 2.56).

More complex societies have worse crises. That is Tainter's conclusion without Tainter's
mechanism: the scale of the fall tracks the height of the structure, and nothing about how
the structure was managed adds anything to the prediction.

## What this actually does

**Historical layer.** Seshat's Equinox2020 release gives 1,494 region-century observations
across 35 Natural Geographic Areas and 444 polities, each coded on nine dimensions of
social complexity plus warfare, agriculture and institutional variables.

**Collapse is defined endogenously**, not taken from a list of famous disasters. Tainter's
own definition — "a rapid, significant loss of an established level of sociopolitical
complexity" — is implemented literally, each clause as a testable condition on the
complexity series. Those derived labels are then validated against the 168 expert-coded
crisis cases in Seshat CrisisDB, and the agreement rate is reported as a finding rather
than assumed.

**Features are lagged**, computed from a 300-year trailing window and used to predict
onset in the following 200 years, so nothing contemporaneous with the collapse can leak
in. They operationalise seven mechanisms: complexity level, marginal returns (and their
*change*, which is Tainter's actual claim), brittleness from over-optimisation, loss of
adaptive capacity, overextension of territory relative to administrative reach, lagged
internal and elite conflict, and controls for Seshat's own uneven coding density.

**Validation is adversarial.** Leave-one-region-out across all 35 NGAs, time-blocked
splits, single-feature baselines, and a permutation null with labels shuffled within
region. If the model does not clear the 95th percentile of the null, the run says so.

**Contemporary layer.** World Bank WDI (325 indicators, refreshed monthly) plus V-Dem
provide modern analogues of the same seven constructs. Two scores are produced — one
applying the fitted historical coefficients, one a flat theory-weighted average with no
historical model involved — and their rank correlation is reported. Monte Carlo intervals
propagate coefficient uncertainty; countries whose data coverage is too thin are excluded
from the headline ranking rather than quietly imputed to the median.

## Running it

```bash
bash run_all.sh
```

Roughly ten minutes, most of it the permutation test. Individual steps:

| Step | Script | Produces |
|---|---|---|
| 00 | `pipeline/00_fetch_data.py` | Seshat, WDI, V-Dem into `data/raw/` + commit manifest |
| 01 | `pipeline/01_build_panel.py` | `data/interim/panel.csv` |
| 02 | `pipeline/02_labels.py` | collapse labels, threshold sensitivity, CrisisDB validation |
| 02b | `pipeline/02b_slim_vdem.py` | `data/interim/vdem_slim.csv` (non-fatal if it OOMs) |
| 03 | `pipeline/03_features.py` | `data/processed/features.csv` |
| 04 | `pipeline/04_model.py` | coefficients, validation, `model_card.json` |
| 05 | `pipeline/05_contemporary.py` | `outputs/contemporary_ranking.csv` |
| 06 | `pipeline/06_workbook.py` | `outputs/collapse_fragility_ranking.xlsx` |

Note: V-Dem's country-year file is ~27,000 × 4,600 and cannot be loaded in a 4 GB sandbox;
no usable CSV mirror exists. Step 02b fails gracefully and the contemporary layer proxies
state capacity with registration completeness, statistical capacity and tax take instead.
Corruption, polarisation and civil-society measures are absent.

Network note: the pipeline fetches everything by `git clone` from github.com, because that
and PyPI are the only hosts reachable from the intended sandbox. See
`NOTES_data_recon.md` for the reachability testing behind that choice.

## Reading the output honestly

**The ranking is not a forecast.** `hazard_score` is a standardised position within the
modern cross-section, passed through coefficients fitted on pre-modern societies. It
measures *structural resemblance to historical pre-collapse configurations*. A state can
score badly and persist for a century; a state can score well and fail next year for
reasons entirely outside the model.

**Probabilities are deliberately uncalibrated.** The fit uses balanced class weights, so
predicted values are useful for ordering and useless as absolute risks. This is recorded
in `model_card.json`.

**The construct-validity gap is the real limitation**, larger than any statistical
uncertainty the code reports. "Info" in a Bronze Age polity and fixed-broadband
subscriptions per hundred people are not the same variable in different clothing. The
model transfers a *rank position on an analogy*, and no confidence interval captures the
risk that the analogy is simply wrong.

**Two structural biases worth naming.** Seshat's 35 NGAs are not a random sample of human
societies — they were chosen partly for data availability, which correlates with literacy,
which correlates with the kind of state that leaves records. And modern states have
capacities no historical polity had: nuclear deterrence, global capital markets,
industrial agriculture, and an international system that props up formally sovereign
states well past the point where a pre-modern polity would have dissolved. Every one of
those cuts against naive transfer, and mostly in the direction of the model overstating
modern fragility.

**Where the model fails is in the outputs too.** `label_disagreements.csv` lists cases
where the endogenous definition and the expert coders part company;
`model_validation.json` includes the permutation null and single-feature baselines. If a
single feature matches the full model, the full model has not earned its complexity —
which would be a pleasingly Tainterian result.

## Layout

```
pipeline/           numbered scripts, run in order; common.py holds shared utilities
data/raw/           fetched sources + MANIFEST.json with upstream commit SHAs
data/interim/       panel, labels, slim V-Dem
data/processed/     modelling matrix
outputs/            coefficients, validation, rankings, figures
NOTES_data_recon.md data-source reconnaissance and network constraints
```

## Sources and licensing

- **Seshat: Global History Databank**, Equinox2020 release, via
  [github.com/datasets/seshat](https://github.com/datasets/seshat) and
  [github.com/seshatdb/Equinox_Data](https://github.com/seshatdb/Equinox_Data).
  CC BY-NC-SA. Turchin et al., "Quantitative historical analysis uncovers a single
  dimension of complexity that structures global variation in human social organization,"
  *PNAS* 115(2), 2018.
- **Seshat CrisisDB**, Navigating Polycrisis crisis-consequences data, 2023.03.
- **World Development Indicators**, World Bank, via
  [github.com/datasets/world-development-indicators](https://github.com/datasets/world-development-indicators).
- **V-Dem**, via [github.com/vdeminstitute/vdemdata](https://github.com/vdeminstitute/vdemdata).

Theoretical framing: Joseph Tainter, *The Collapse of Complex Societies* (1988); Peter
Turchin, *Ages of Discord* (2016) and the structural-demographic literature on elite
overproduction; Karl Butzer, "Collapse, environment, and society," *PNAS* 109(10), 2012;
Guy Middleton, *Understanding Collapse* (2017) on why most collapse narratives overstate
their case.
