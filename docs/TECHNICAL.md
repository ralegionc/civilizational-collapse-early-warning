# Civilizational Collapse Early Warning: technical write-up

For a plain-language introduction, start with the [README](../README.md).

**Taking Tainter seriously enough to measure him, and reporting that he does not
survive the measurement.**

Joseph Tainter's *The Collapse of Complex Societies* (1988) argues that societies
collapse because complexity delivers declining marginal returns. Investment in
administration, infrastructure and information processing keeps rising while the
benefit per unit falls, until the structure cannot pay for itself.

It is the most cited theory of collapse and almost nobody tests it. This project
operationalises each of its mechanisms as a measurable quantity on 1,472
region-centuries of real historical data, fits a survival model, validates it
adversarially, and then points the fitted model at the present.

**The result is negative, and the negative result is the finding.**

```
$ bash run_all.sh

  panel        Seshat Equinox2020: 1,472 region-centuries, 35 NGAs, 372 polities
  labels       collapse defined endogenously from Tainter's own wording
  features     25 indicators, 300-year trailing window, 200-year forward horizon

  leave-one-region-out AUC, 35 folds            0.813
  permutation null, 95th percentile             0.621     <- clears it
  complexity level alone                        0.855     <- beats all 25
  mechanism-free synthetic null                 0.781     <- reproduces most of it
  residualised at fit time (correct spec)       0.599     <- below the null
  fitted vs theory-weighted transfer, rho       0.144     <- does not transfer

  independent outcome: 169 historian-coded crises
  mechanism features -> fragmentation           0.494     p = 0.63
  mechanism features -> elite mobility          0.412     p = 1.00
  complexity level  -> crisis severity          0.732     survives every attack
```

---

## What the numbers mean

**It looks strong, then two tests take almost all of it away.**

Out-of-sample AUC of 0.813 across 35 leave-one-region-out folds, against a
permutation null topping out at 0.621, is a 5.9 times lift over the base rate.
That is where most projects would stop.

**A single variable beats the whole apparatus.** How complex a society already is
scores 0.855 on its own. All 25 engineered indicators together score 0.813. A
model of diminishing returns to complexity, exhibiting diminishing returns to
complexity.

**A mechanism-free null reproduces most of it.** Random walks whose step size
depends on complexity and on nothing else reach 0.781, with a maximum of 0.849
across 55 draws against the observed 0.855. Roughly 79% of the gap between chance
and the headline is manufactured by the definitional coupling: collapse *is* loss
of complexity, and only complex societies have complexity to lose.

**Conditional on complexity, the mechanisms predict nothing.** Residualising the
mechanism features at fit time rather than only at transfer time, which is the
specification that makes coefficients mean the same thing in both places, drops
out-of-sample AUC to 0.599. That is below the permutation null.

**The transfer to the present does not hold.** Two rankings of the same countries
on the same constructs, one using fitted historical coefficients and one a flat
theory-weighted average, correlate at rho 0.144. The historical model is
contributing almost nothing to the modern ordering.

The obvious defence is that complexity loss nearly restates complexity, so the
test was rigged. That defence was tested too, against 169 historian-coded crisis
episodes whose recorded consequences (fragmentation, elite downward mobility, mass
killing, an ordinal severity score) have no connection to the Seshat complexity
index. The mechanism indicators land at or below chance on both, with permutation
p-values of 0.63 and 1.00.

## The one thing that survives

Complexity level alone predicts crisis *severity* at AUC 0.732 against that
independent outcome, and it survives being attacked.

The obvious objection is that big, well-documented societies simply leave more
evidence of catastrophe. That fails: coding density predicts severity at R-squared
0.002 and AUC 0.521, and adding it *raises* the complexity coefficient rather than
absorbing it.

More importantly the effect holds within regions, under fixed effects, using only
variation as a single region rises and falls across its own history: +0.717
severity points per standard deviation, region-clustered t = 2.56.

More complex societies have worse crises. That is Tainter's conclusion without
Tainter's mechanism. The scale of the fall tracks the height of the structure, and
nothing about how the structure was managed adds anything to the prediction.

---

## Why this is interesting

**Collapse is defined endogenously, not from a list of famous disasters.**
Tainter's own definition, "a rapid, significant loss of an established level of
sociopolitical complexity", is implemented literally, each clause as a testable
condition on the complexity series. Deriving labels from a canon of known
collapses would guarantee finding what everyone already believes.

**The derived labels are then validated against experts and the disagreement is
published.** Agreement with the 169 expert-coded CrisisDB cases is reported as a
finding, and `outputs/label_disagreements.csv` lists every case where the
endogenous definition and the human coders part company.

**Every step writes out the evidence against itself.** Permutation nulls,
single-feature baselines, synthetic mechanism-free nulls, threshold sensitivity,
confound tests. If a single feature matches the full model, the full model has not
earned its complexity, which would be a pleasingly Tainterian result. It does.

**Nothing contemporaneous can leak.** Features come from a 300-year trailing
window and predict onset in the following 200 years.

---

## Architecture

```
   00_fetch_data.py      Seshat Equinox2020 + CrisisDB, World Bank WDI, V-Dem
        |                all by git clone; MANIFEST.json records upstream SHAs
        v
   01_build_panel.py     1,472 region-centuries x 78 cols
        |                9 complexity dimensions + warfare, agriculture, institutions
        v
   02_labels.py          Tainter's definition as testable conditions on the series
        |                -> threshold sensitivity, CrisisDB agreement, disagreements
   02b_slim_vdem.py      (non-fatal if it OOMs; see the V-Dem note below)
        |
        v
   03_features.py        25 indicators over 7 mechanisms, 300y window / 200y horizon
        |                -> 1,153 modelling rows
        v
   04_model.py           leave-one-region-out x35, time-blocked splits,
        |                single-feature baselines, permutation null
        |                -> model_coefficients.csv, model_validation.json, model_card.json
        |
        +--> 05_contemporary.py   WDI + V-Dem analogues -> contemporary_ranking.csv
        |                         two scores: fitted coefficients, theory-weighted flat
        +--> 06_workbook.py       collapse_fragility_ranking.xlsx
        +--> 07_synthetic_null.py mechanism-free random walks, 55 draws
        +--> 08_crisis_outcome.py against 169 historian-coded episodes
        +--> 09_confound_test.py  coding density as a rival explanation
```

The seven mechanisms are complexity level, marginal returns and their change
(which is Tainter's actual claim, not the level), brittleness from
over-optimisation, loss of adaptive capacity, overextension of territory relative
to administrative reach, lagged internal and elite conflict, and controls for
Seshat's uneven coding density.

## Running it

```bash
bash run_all.sh
```

Roughly ten minutes, most of it the permutation test.

| Step | Script | Produces |
|---|---|---|
| 00 | `00_fetch_data.py` | Seshat, WDI, V-Dem into `data/raw/` plus commit manifest |
| 01 | `01_build_panel.py` | `data/interim/panel.csv` |
| 02 | `02_labels.py` | Labels, threshold sensitivity, CrisisDB validation |
| 02b | `02b_slim_vdem.py` | `data/interim/vdem_slim.csv`, non-fatal if it OOMs |
| 03 | `03_features.py` | `data/processed/features.csv` |
| 04 | `04_model.py` | Coefficients, validation, `model_card.json` |
| 05 | `05_contemporary.py` | `outputs/contemporary_ranking.csv` |
| 06 | `06_workbook.py` | `outputs/collapse_fragility_ranking.xlsx` |
| 07 | `07_synthetic_null.py` | `outputs/synthetic_null_summary.csv` |
| 08 | `08_crisis_outcome.py` | `outputs/crisis_outcome_results.json` |
| 09 | `09_confound_test.py` | `outputs/confound_test.json` |

Two operational notes. V-Dem's country-year file is roughly 27,000 by 4,600 and
cannot be loaded in a 4 GB sandbox, and no usable CSV mirror exists. Step 02b
fails gracefully, and the contemporary layer proxies state capacity with
registration completeness, statistical capacity and tax take instead. Corruption,
polarisation and civil-society measures are therefore absent.

Everything is fetched by `git clone` from github.com, because that and PyPI were
the only hosts reachable from the intended sandbox. `NOTES_data_recon.md` records
the reachability testing behind that choice, including which endpoints returned
000.

## Outputs

| File | Contents |
|---|---|
| `collapse_fragility_ranking.xlsx` | The ranking itself, for reading |
| `contemporary_ranking.csv` | Modern states scored, with Monte Carlo intervals |
| `model_validation.json` | Permutation null, single-feature baselines, fold AUCs |
| `model_coefficients.csv` | Fitted coefficients with the transfer variant alongside |
| `synthetic_null_summary.csv` | 55 mechanism-free draws, mean and max |
| `crisis_outcome_results.json` | Against 169 expert-coded episodes, with p-values |
| `confound_test.json` | Coding density tested as a rival explanation |
| `label_disagreements.csv` | Where the endogenous definition and experts differ |
| `label_sensitivity.csv` | How the labels move as thresholds move |
| `model_card.json` | Including the note that probabilities are uncalibrated |

## Reading the output honestly

**The ranking is not a forecast.** `hazard_score` is a standardised position within
the modern cross-section, passed through coefficients fitted on pre-modern
societies. It measures structural resemblance to historical pre-collapse
configurations. A state can score badly and persist for a century, or score well
and fail next year for reasons entirely outside the model.

**Probabilities are deliberately uncalibrated.** The fit uses balanced class
weights, so predicted values order well and mean nothing as absolute risks. This
is recorded in `model_card.json`.

**The construct-validity gap is the real limitation**, larger than any statistical
uncertainty the code reports. "Info" in a Bronze Age polity and fixed-broadband
subscriptions per hundred people are not the same variable in different clothing.
The model transfers a rank position on an analogy, and no confidence interval
captures the risk that the analogy is simply wrong.

**Two structural biases worth naming.** Seshat's 35 NGAs are not a random sample
of human societies. They were chosen partly for data availability, which
correlates with literacy, which correlates with the kind of state that leaves
records. And modern states have capacities no historical polity had: nuclear
deterrence, global capital markets, industrial agriculture, and an international
system that props up formally sovereign states well past the point where a
pre-modern polity would have dissolved. Every one of those cuts against naive
transfer, mostly in the direction of overstating modern fragility.

## Roadmap

- Replace the V-Dem proxy set once a memory-feasible mirror exists, which would
  restore corruption, polarisation and civil-society measures to the modern layer
- Test mechanisms that are not definitionally coupled to complexity, since the
  coupling is what the synthetic null exposes
- Widen CrisisDB coverage beyond 169 episodes, which is the binding constraint on
  the independent-outcome test
- Report the severity result, the one finding that survives, as a standalone
  analysis rather than as a footnote to a negative headline

## Sources and licensing

- **Seshat: Global History Databank**, Equinox2020, via
  [datasets/seshat](https://github.com/datasets/seshat) and
  [seshatdb/Equinox_Data](https://github.com/seshatdb/Equinox_Data). CC BY-NC-SA.
  Turchin et al., "Quantitative historical analysis uncovers a single dimension of
  complexity that structures global variation in human social organization",
  *PNAS* 115(2), 2018.
- **Seshat CrisisDB**, Navigating Polycrisis crisis-consequences data, 2023.03.
- **World Development Indicators**, World Bank, via
  [datasets/world-development-indicators](https://github.com/datasets/world-development-indicators).
- **V-Dem**, via [vdeminstitute/vdemdata](https://github.com/vdeminstitute/vdemdata).

Theoretical framing: Joseph Tainter, *The Collapse of Complex Societies* (1988);
Peter Turchin, *Ages of Discord* (2016) and the structural-demographic literature
on elite overproduction; Karl Butzer, "Collapse, environment, and society", *PNAS*
109(10), 2012; Guy Middleton, *Understanding Collapse* (2017) on why most collapse
narratives overstate their case.

## License

The code in this repository is MIT. See [LICENSE](../LICENSE).

The bundled data is not, and this distinction matters. Seshat Equinox2020 and
CrisisDB are released under **CC BY-NC-SA**, which is non-commercial and
share-alike. Files under `data/raw/seshat/` carry that licence, not MIT, and
redistributing or building on them commercially is not permitted by it. World
Bank WDI and V-Dem have their own terms.

If you only want the method, take the code. If you want the data, go to the
upstream sources and accept their terms directly.

---

**Start with [`FINDINGS.md`](../FINDINGS.md)** for the full methods and results
write-up, or open `outputs/collapse_fragility_ranking.xlsx` for the ranking.
