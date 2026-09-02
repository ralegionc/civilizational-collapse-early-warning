# Civilizational collapse early warning — methods and findings

*Built on Seshat Equinox2020 (1,472 region-centuries, 35 world regions, 372 polities,
13,600 BCE – 1900 CE), Seshat CrisisDB (169 expert-coded crisis cases), and World Bank
World Development Indicators (59 series, current to July 2026).*

---

## The short version

**The model appears to work, and then two tests take almost all of it away.**

It looks strong at first: out-of-sample AUC **0.813** across 35 leave-one-region-out folds,
against a permutation null whose 95th percentile is 0.621. A 5.9× lift over the base rate.

But **a single variable beats the whole apparatus.** How complex a society already is scores
AUC **0.855** alone. All 25 engineered indicators together score 0.813. Every mechanism
Tainter proposes adds nothing out of sample once you know the level.

So the level effect was tested against data containing no mechanism whatsoever — random
walks whose step size depends on complexity but on nothing else. **That null reaches AUC
0.781.** Roughly nine-tenths of the apparently strong result is reproducible from a process
with no declining returns, no brittleness, no adaptive failure — nothing but the arithmetic
of the definition. Observed 0.855 against a null maximum of 0.849 over 55 draws. The margin
is real but thin.

And when the mechanism features are made properly independent of complexity — residualised
at fit time rather than only at transfer time, which is what makes the coefficients mean the
same thing in both places — out-of-sample performance falls to **AUC 0.599**, *below* the
permutation null's 0.621. Conditional on how complex a society already is, these indicators
predict nothing.

The obvious defence is that complexity loss is nearly a restatement of complexity, so the
test was unfair. That defence was then tested too, against 169 historian-coded crisis
episodes whose consequences — fragmentation, elite downward mobility, mass killing, an
ordinal severity score — have nothing to do with the Seshat complexity index. **The
mechanism indicators land at or below chance on both**, with permutation p-values of 0.63
and 1.00.

**The honest conclusion is a negative one.** Tainter's mechanisms, operationalised as
faithfully as this data allows, carry no detectable independent signal — not about
complexity loss, and not about the crisis outcomes historians actually record.

**One thing survives, and it survives being attacked.** Complexity level alone predicts
crisis *severity* at AUC 0.732 against that independent outcome. The obvious objection — that
big, well-documented societies just leave more evidence of catastrophe — does not hold:
coding density predicts severity at R² 0.002 and AUC 0.521, and adding it *raises* the
complexity coefficient. Most importantly the effect holds **within regions**, using only
variation as a single region rises and falls over its own history (+0.717 severity points
per standard deviation, region-clustered t = 2.56).

So: more complex societies have worse crises, robustly. That is Tainter's conclusion without
Tainter's mechanism — the scale of the fall tracks the height of the structure, and nothing
about how the structure was managed adds anything to the prediction.

The ranked list of contemporary states below rests on coefficients that fail their own
validation, and is reported as a demonstration of that failure rather than as a result.

---

## 1. Defining collapse without begging the question

Most collapse studies start from a list: Rome, the Maya, the Bronze Age. That list is the
conclusion smuggled into the premises. Instead, Tainter's own definition was implemented
literally, as four independently testable conditions on the complexity series:

> "a rapid, significant loss of an established level of sociopolitical complexity"

| Clause | Implementation |
|---|---|
| *established* | the level must have held for ≥200 years — a society already sliding is not collapsing again |
| *significant* | the drop exceeds θ, set as a quantile of observed 200-year transitions |
| *rapid* | the drop completes within 200 years |
| *loss* | complexity must stay down ≥100 years after the trough, not bounce back |

Complexity is Seshat's `SPC` — the first principal component of the nine complexity
characteristics (population, territory, capital size, hierarchy, government, infrastructure,
information systems, texts, money), from Turchin et al. (2018).

**θ is set on the change distribution, not the cross-section.** The first attempt used
multiples of the cross-sectional standard deviation of complexity and produced seven events
in ten millennia. That was a mistake worth recording: the cross-sectional sd (1.48) is
dominated by the gap between foragers and empires, so "one standard deviation" describes a
fall no society survives to be measured twice. Setting θ as a quantile of the *observed
200-year changes* asks the right question — steeper than what fraction of transitions that
actually happened?

At **q = 0.07** (a drop of 0.253 index units, steeper than 93% of all observed transitions)
the definition yields **50 onsets**, a 3.4% base rate.

### Does it agree with historians?

The derived labels were matched against Seshat CrisisDB by fuzzy polity-name and date
overlap: **122 of 169** crisis cases matched a Seshat polity, of which 47 are coded as
collapse or fragmentation.

- **61.7%** of expert-coded collapse cases are recovered by the endogenous definition
- **69.4%** of derived onsets fall near a coded crisis, in regions CrisisDB covers

Both around two-thirds. The 32 disagreements are written out rather than smoothed over, and
they are informative. The definition misses the fall of the Neo-Assyrian Empire, the Muslim
conquest of the Sasanians, and the Hundred Years' War — all cases where the *state* changed
hands violently but the region's measured complexity barely moved. That is arguably correct
behaviour: Tainter's subject is loss of complexity, not loss of a dynasty. Conquest by an
equally complex neighbour is not collapse in his sense. But it means this model is
constitutionally blind to a category of catastrophe that people ordinarily call collapse.

Threshold sensitivity is reported across q ∈ [0.02, 0.15] in `label_sensitivity.csv`; recall
and corroboration trade off monotonically, and q = 0.07 maximises their joint value.

---

## 2. The model

**Specification.** Discrete-time survival on region-centuries. Outcome: does a collapse
onset fall in the next 200 years? Link: complementary log-log, the discrete-time analogue of
proportional hazards. Ridge-penalised for prediction; unpenalised cloglog for interpretable
coefficients; 400-draw region-clustered bootstrap for intervals, because observations within
a region are anything but independent.

**Features.** 25 indicators, all computed from a trailing 300-year window, so nothing
contemporaneous with the outcome can leak in. Seven families:

1. **Level** — complexity and its trailing rate of change
2. **Marginal returns** — Δbenefit / Δinvestment, and crucially *its change*, since Tainter's claim is about the derivative
3. **Brittleness** — subsystems near their ceiling with no dispersion left between them
4. **Adaptive capacity** — stagnation at a high level; no new institution adopted in 300 years
5. **Overextension** — territory outrunning the information and transport reach that administers it
6. **Stress** — lagged internal, intra-elite and external conflict; military burden
7. **Controls** — polity age, and Seshat's own coding density

**Risk set.** 1,153 region-centuries, 44 onsets, 27 regions, after dropping observations
already inside a collapse run, right-censored tails, and rows without 300 years of history.

### Validation

| Test | Result |
|---|---|
| Leave-one-region-out AUC | **0.813** (AP 0.223, lift 5.9×, base rate 3.8%) |
| Permutation null (200 draws, labels shuffled within region) | mean 0.520, 95th pct **0.621** |
| Clears the null? | **yes** |
| Beats the best single feature? | **no** |
| Time-blocked, train < 500 BCE | 0.802 |
| Time-blocked, train < 1 CE | 0.724 |
| Time-blocked, train < 500 CE | 0.657 |
| Time-blocked, train < 1000 CE | 0.690 |

The time-blocked decline from 0.80 to ~0.67 is worth noting: a model fitted on antiquity
transfers to the medieval world noticeably worse than it transfers across space. If
performance degrades that much over two millennia, its transfer across the industrial
revolution is a much larger extrapolation than anything tested here.

**The permutation null is too weak, and section 3.3 replaces it.** Shuffling labels within a
region destroys the relationship between complexity and collapse entirely — including the
part that follows from the definition rather than from any mechanism. Clearing it is a low
bar. The right null preserves the definitional coupling and removes only the mechanism.

---

## 3. The uncomfortable results

### 3.1 Complexity level beats everything

| Model | Features | AUC |
|---|---|---|
| Level + brittleness | 4 | **0.859** |
| Level family alone | 3 | 0.858 |
| **Complexity level alone** | **1** | **0.855** |
| Level + marginal returns | 6 | 0.848 |
| Everything except level | 24 | 0.814 |
| **Full model** | **25** | **0.813** |
| Marginal returns alone | 5 | 0.795 |
| Adaptive capacity alone | 3 | 0.742 |
| Stress and conflict alone | 7 | 0.656 |

The event rate rises monotonically with complexity — one event across the entire bottom five
deciles, ~3% in the middle, **20.9% in the top decile**.

Part of this is definitional and should be discounted: collapse *is* loss of complexity, so
you must have complexity to lose. But it is not only that. Restricted to the high-complexity
half — where every observation has ample room to fall — level alone still scores 0.737 and
still beats the full model's 0.693. The finding survives the obvious correction.

The honest reading is Tainter's own thesis in its strongest and barest form: **complexity is
itself the hazard.** The elaborate mechanism story adds no predictive content beyond it.

One caveat that cuts the other way: the control family alone (polity age and Seshat coding
density) scores 0.801. Coding density correlates 0.66 with complexity — better-documented
societies are more complex — so much of this is the level effect in disguise. But it is a
reminder that some of what looks like signal is an artefact of who left records.

### 3.2 Individual coefficients are not interpretable

| Feature | Coefficient | 95% CI |
|---|---|---|
| benefit_growth | +0.905 | [+0.28, +1.47] |
| slack | +0.746 | [−0.66, +1.50] |
| brittleness | +0.701 | [+0.08, +1.27] |
| prop_coded | +0.579 | [−0.48, +1.42] |
| overextension | +0.524 | [−0.01, +1.22] |
| terr_growth | −0.502 | [−1.01, +0.11] |

Only two of these intervals exclude zero — `benefit_growth` and `brittleness` — and across
all 25 features, only those same two do. The features are heavily correlated and ridge splits
credit among them arbitrarily; `slack` and `brittleness` carry opposite-signed versions of
the same construct and both come out positive. Read the family-level comparison above, not
this table.

The one robust finding: **`benefit_growth` is positive.** Rapid demographic and territorial
expansion in the preceding three centuries *raises* collapse hazard. Societies do not
generally slide gently into collapse from stagnation; they grow fast and then fall. That is
consistent with the structural-demographic account, and it is the single most reliable
mechanism signal in the data.

Declining marginal returns points the right way — inverted AUC 0.609, coefficient negative
as theory predicts — but weakly, and it does not survive conditioning on level.

### 3.3 Nine-tenths of the level effect survives deleting the mechanism

The obvious deflationary reading of 3.1 is that collapse is *defined* as losing complexity,
so only complex societies are eligible. To test it, three synthetic datasets were pushed
through the identical labelling and modelling pipeline, each containing no mechanism at all
— no declining returns, no brittleness, no adaptive failure. Complexity is simply a random
walk. Each series starts from its region's true initial value, keeps the real time grid and
gaps, and is clipped to the observed range.

| Null | What it preserves | Level-only AUC (null) | vs observed 0.855 |
|---|---|---|---|
| `bootstrap` | marginal distribution of real steps | 0.518 (max 0.627) | p < 0.001 |
| `iid` | constant-variance random walk | 0.671 (max 0.735) | p < 0.001 |
| **`level_cond`** | **step size varies with complexity, as it really does** | **0.781 (p95 0.831, max 0.849)** | **p < 0.001, but barely** |

`level_cond` is the null that matters. It reproduces the one feature of the real data that
could manufacture the level effect — big societies swing more widely — while containing
nothing else. It reaches **0.781** against the observed 0.855, and over 55 draws its maximum
is 0.849. The observed value clears the null, but by less than the spread of the null itself.

The same pattern holds for the full model (null 0.742, observed 0.813, p = 0.018) and for
the striking decile gradient: the top-decile event rate that looked so convincing at 20.9%
arises at **12.6%** in mechanism-free data, with a null maximum of 18.3%.

So the honest accounting is roughly: of the gap between chance (0.5) and the observed 0.855,
about **79%** is manufactured by the definitional coupling between complexity and collapse.
What remains is real, but it is a much smaller claim than the headline number suggests.

### 3.4 Conditional on complexity, the mechanism indicators predict nothing

The first version of this pipeline fitted coefficients on raw features and then applied them,
in the contemporary step, to features residualised against development level. That is a
mismatch: the coefficients were never estimated conditional on level, so they cannot honestly
be applied to level-conditional inputs.

Residualising at fit time as well — so a coefficient means "per standard deviation of this
indicator, *holding complexity fixed*" — is the correct specification, and it is brutal:

| Transfer model (high-complexity half, 20 mechanism features) | LORO AUC |
|---|---|
| Raw features | 0.715 |
| **Level-residualised (correct specification)** | **0.599** |
| Permutation null, 95th percentile | 0.621 |

The correctly specified model does not clear even the weak null. The 0.715 was complexity
level leaking through the mechanism features, not mechanism.

This is the single most important result in the project, and it was produced by fixing a bug
in my own method rather than by finding anything in the data.

### 3.5 The rescue attempt failed: on an independent outcome, the mechanisms predict nothing

Sections 3.1–3.4 all have the same escape hatch. The outcome was complexity loss, so of
course complexity dominated, and "Tainter's mechanisms don't predict collapse" might really
just mean "they don't predict a quantity that is nearly a restatement of the predictor."

CrisisDB closes the hatch. Its 169 episodes are coded by historians on consequences that
have no connection to the Seshat complexity index. Two outcomes were built from them,
deliberately excluding `uprising` and `civil.war` — the feature set contains lagged internal
conflict, so predicting those would largely measure autocorrelation and would flatter the
model.

Restricting to the windows each region's coded cases actually span — so a zero means "no
crisis coded where the coders were looking" rather than "nobody looked" — gives 274
region-centuries across 24 regions.

| Model | Fragmentation / elite collapse (93 events, 34%) | Severity ≥ 5 (56 events, 20%) |
|---|---|---|
| Full model, 25 features | 0.509 | 0.571 |
| **Complexity level alone** | **0.589** | **0.732** |
| Mechanism only, 20 features | 0.506 | 0.587 |
| **Mechanism only, level-residualised** | **0.494** | **0.412** |
| Permutation p, residualised | 0.63 | 1.00 |

The mechanism indicators land **at or below chance** on both outcomes, with permutation
p-values of 0.63 and 1.00. This is as clean a negative as the data can produce: given three
centuries of history on declining marginal returns, brittleness, adaptive capacity,
overextension and elite conflict, the model cannot tell which regions were about to
fragment, lose their elites, or suffer their worst crises.

**But the level effect partly survives.** Complexity alone predicts crisis severity at
**0.732** against an outcome no complexity index touched. That cannot be explained by the
definitional coupling, and it is the one genuinely positive result in the project: *more
complex societies have worse crises.* It is Tainter's conclusion without Tainter's
mechanism — the scale of the fall tracks the height of the structure, and nothing about how
the structure was managed adds anything.

That result was then attacked directly — see 3.6 — and it holds.

**Power.** 274 observations and 56–93 events can reliably detect an AUC around 0.65 or
better. So this rules out a moderate-to-large mechanism effect, not a small one. The claim
is "no large effect," not "no effect."

*(Recovering the `.inf` codings — CrisisDB's marker for "inferred present", which the
step-02 parser had been silently coercing to missing — restored 58 codings across the
consequence columns. Fixing that changed the sample, not the conclusion.)*

### 3.6 The surviving result is not a documentation artefact

Complexity predicting crisis severity is the project's one positive finding, so it deserved
the same hostility as everything else. The obvious alternative: severity is a judgement made
from surviving evidence, and large, literate, well-excavated societies leave more of it.
"Bigger structures fall harder" and "we see big falls better" predict the same data.

Four tests, on 118 coded crises with severity, complexity and Seshat's coding density:

| Test | Result |
|---|---|
| Severity ~ complexity | **+0.658 per sd** (t = 3.51), R² 0.108 |
| Severity ~ coding density | +0.091 (t = 0.56), **R² 0.002** |
| Severity ~ both | complexity **+0.711** (t = 3.82); coding density −0.153 (ns) |
| AUC, complexity alone | **0.732** |
| AUC, coding density alone | **0.521** — chance |
| Crises coded per region | correlates 0.39 with complexity, **0.04** with coding density |
| **Within region (region fixed effects)** | complexity **+0.717** (t = 2.56, sig); coding density ns |

Coding density does essentially nothing on its own — R² of 0.002, AUC of 0.521 — and adding
it *raises* the complexity coefficient slightly rather than absorbing it. The confound is not
there.

The fourth test is the one that matters. With region fixed effects, the estimate uses only
variation *within* a single region as it rises and falls across its own history, so any
difference in how well-studied regions are is held constant by construction. Complexity
still predicts severity at +0.717 points per standard deviation, significant at 5% with
region-clustered standard errors, across 101 crises in 17 regions.

**Effect size, stated honestly.** Severity is a 0–7 scale and complexity explains about 10%
of its variance. Real, robust, and modest. And severity remains an expert judgement, not a
body count — this shows the raters' assessments track complexity within a region over time,
which is the strongest claim the data supports.

### 3.7 The transfer to modern states does not hold up

This is where the exercise gets genuinely difficult, and two failures had to be fixed before
the numbers were even coherent.

**Failure one: the model ranked Denmark above Syria.** Fitted on the full historical range,
the strongest transferable feature is complexity investment, with a positive coefficient. Every
modern rich state scores high on it. So the naive transfer declared Hong Kong, Denmark,
Singapore and Switzerland the most fragile states on earth, and Syria the *safest*.

The diagnosis matters: a model trained across the forager-to-empire range **cannot
distinguish "not yet complex" from "no longer complex."** Syria scores low on every
complexity-investment indicator because its state apparatus has already gone, and the model
reads absence of fragile complexity as safety.

Two corrections follow, both mirroring what the historical pipeline already does:

- **Fit the transfer model on the high-complexity half only** — the only historical
  subsample modern states resemble — with the level family excluded, since all modern states
  sit above the top of the historical range and applying a level coefficient to them is
  extrapolation wearing the costume of inference.
- **Residualise every modern feature against modern development level.** The question that
  transfers is not "is this state complex?" but "is this state *more brittle, more stagnant,
  more overextended than its level of development predicts*?"

**Failure two: no modern risk set.** Step 03 drops historical observations already inside a
collapse run, because a polity mid-collapse is not at risk of *beginning* one. The
contemporary layer needed the same filter and did not have it. Ten states are now held out
as already contracting: **Syria, Libya, Lebanon, Myanmar, Zimbabwe, Cuba, Egypt, Timor-Leste,
Gambia, Cyprus.** Several of them score highest of all on the theory-weighted index. They
are not safe; they are past the question this model asks.

**What remains after both fixes is still not robust.** The Spearman correlation between the
fitted ranking and the theory-weighted ranking is **0.144**. Two reasonable methods, same
data, same constructs, near-unrelated answers.

---

## 4. The ranked list

149 states over one million people, at risk of onset, scored on development-residualised
mechanism features.

> **The coefficients producing this ranking score AUC 0.599 out of sample — below the
> permutation null.** It is included because the exercise was asked for and because seeing
> what a failed transfer produces is more informative than describing one. It should not be
> used for anything. Bands are marginally more defensible than ranks; neither is reliable.

### Highest fragility band

| # | State | Score | 80% interval | Theory score |
|---|---|---|---|---|
| 1 | Hong Kong SAR | +3.66 | [+1.71, +5.55] | +0.17 |
| 2 | Mozambique | +3.25 | [+1.15, +5.19] | +0.09 |
| 3 | India | +3.14 | [+1.09, +5.14] | +0.33 |
| 4 | Senegal | +2.80 | [+0.30, +5.14] | −0.48 |
| 5 | Angola | +2.69 | [+1.22, +4.12] | +0.51 |
| 6 | China | +2.57 | [+0.36, +4.73] | −0.17 |
| 7 | Ethiopia | +2.45 | [+0.94, +3.93] | −0.13 |
| 8 | Ireland | +2.40 | [−0.09, +4.72] | −0.28 |
| 9 | Zambia | +2.28 | [+0.62, +3.90] | +0.08 |
| 10 | Malawi | +2.24 | [−0.11, +4.43] | +0.10 |
| 11 | Bahrain | +2.13 | [−0.72, +4.85] | +0.25 |
| 12 | Yemen | +2.12 | [−0.86, +5.15] | +0.53 |
| 13 | Ghana | +2.04 | [+0.60, +3.45] | −0.48 |
| 14 | United States | +2.00 | [+0.44, +3.55] | +0.17 |
| 15 | Singapore | +1.94 | [−0.87, +4.72] | −0.09 |

Note how little the two columns agree. Senegal and Ghana rank top-five and top-fifteen on
the fitted score while sitting *below average* on theory. Five of the fifteen intervals
include zero. That is the 0.144 correlation made concrete.

### The theory-weighted ranking says something different

Ordering the same constructs by flat theory weights instead of fitted coefficients puts
**Libya, Lebanon, Syria, Ukraine, Djibouti, Algeria, Gabon, Republic of Congo, Trinidad and
Tobago, South Africa, Yemen and Malaysia** at the top — a list dominated by resource-rent
dependence, recent conflict, and fiscal strain. It is more face-valid than the fitted list,
which is exactly why the disagreement is troubling rather than reassuring: the method with
the stronger empirical pedigree produces the less plausible answer.

### Large states, for reference

| State | Rank | Score | Theory |
|---|---|---|---|
| India | 3 | +3.14 | +0.33 |
| China | 6 | +2.57 | −0.17 |
| United States | 14 | +2.00 | +0.17 |
| South Africa | 25 | +1.13 | +0.54 |
| Russia | 26 | +1.06 | +0.09 |
| Nigeria | 30 | +0.94 | −0.02 |
| Brazil | 36 | +0.86 | +0.41 |
| Korea | 37 | +0.86 | −0.19 |
| UK | 47 | +0.57 | −0.00 |
| Japan | 53 | +0.39 | −0.21 |
| Canada | 66 | +0.24 | −0.16 |
| Germany | 77 | +0.08 | −0.27 |
| France | 80 | −0.08 | −0.08 |
| Italy | 86 | −0.27 | +0.22 |

Fitting on level-residualised features pushed the United States from 6th to 14th and China
from 3rd to 6th — a useful measure of how much of the earlier ranking was scale wearing a
mechanism costume. Scale still leaks through `saturation` and `overextension`. China's
interval spans +0.36 to +4.73, wide enough to place it anywhere from roughly fiftieth to
first.

---

## 5. What would have to be true for this to be trustworthy

**Construct validity is the binding constraint, not statistics.** "Information systems" in a
Bronze Age polity and fixed-broadband subscriptions per hundred people are not one variable
in different clothing. Every confidence interval here conditions on the analogy holding, and
none of them covers the risk that it does not.

**Seshat's 35 regions are not a random sample.** They were selected partly for data
availability, which correlates with literacy, which correlates with the kind of state that
leaves records. The control family alone predicting at AUC 0.80 is the measurable shadow of
this.

**Modern states have capacities no historical polity had** — nuclear deterrence, global
capital markets, industrial agriculture, and an international system that keeps formally
sovereign states alive well past the point where a pre-modern polity would have dissolved.
Every one of these cuts against naive transfer, mostly in the direction of overstating
modern fragility.

**Governance data is missing.** V-Dem's country-year file could not be loaded in the
available memory and no usable mirror exists, so corruption, political polarisation and
civil-society measures are absent entirely. State capacity is proxied by birth and death
registration completeness, statistical capacity, tax take and electricity access — decent
legibility-and-extraction measures, but no substitute. Four historical features have no
modern analogue at all: institutional novelty drought, territorial growth, external
conflict, and polity age.

**44 events is a small sample** for 25 features. Ridge shrinkage and region-clustered
bootstrapping are the right responses, but they manage the problem rather than solving it.

### Where to go from here

The three diagnostics that mattered — the synthetic null, the fit-time residualisation, and
the independent CrisisDB outcome — have all now been run, and they agree. The rescue attempt
was the last test that could have produced a positive result, and it did not.

What is left is not a better model but a better-specified question:

1. **Statistical power is the one live objection.** 274 region-centuries can rule out a
   moderate mechanism effect, not a small one. Extending CrisisDB coverage, or coding crisis
   consequences for the regions it skips, is the only way to distinguish "no effect" from
   "an effect too small to see here."
2. **Push on the one thing that worked.** Complexity → crisis severity survived every
   confound test thrown at it, including region fixed effects. It is also the least
   interesting-sounding result in the project and the only one that replicates. Worth
   estimating properly as an ordinal model with the full severity scale, rather than as a
   binary threshold and an OLS approximation.
3. **Get V-Dem and propagate the Seshat multiple imputations.** Both improve measurement.
   Neither will change anything above, and they should be understood as polish.

What should *not* be done is more feature engineering. Twenty-five indicators already
underperform one, and the marginal return on a twenty-sixth is, fittingly, negative.

---

## Reproducing

```bash
bash run_all.sh
```

Steps 00–06; roughly fifteen minutes, most of it the permutation test. Every source is
fetched by `git clone` with commit SHAs recorded in `data/raw/MANIFEST.json`.

### Sources

- **Seshat: Global History Databank**, Equinox2020 release — [github.com/datasets/seshat](https://github.com/datasets/seshat) · CC BY-NC-SA. Turchin et al., "Quantitative historical analysis uncovers a single dimension of complexity that structures global variation in human social organization," *PNAS* 115(2), 2018.
- **Seshat CrisisDB**, Navigating Polycrisis crisis-consequences data, 2023.03.
- **World Development Indicators**, World Bank — [github.com/datasets/world-development-indicators](https://github.com/datasets/world-development-indicators), updated 2026-07-01.
- **V-Dem** — [github.com/vdeminstitute/vdemdata](https://github.com/vdeminstitute/vdemdata) (attempted, not loadable).

Theory: Joseph Tainter, *The Collapse of Complex Societies* (1988) · Peter Turchin, *Ages of
Discord* (2016) · Karl Butzer, "Collapse, environment, and society," *PNAS* 109(10), 2012 ·
Guy Middleton, *Understanding Collapse* (2017), on why most collapse narratives overstate
their case — a caution this document has tried to take seriously about itself.
