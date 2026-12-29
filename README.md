# Can you predict when a civilisation will collapse?

In 1988, the historian Joseph Tainter had a famous idea. Societies solve problems by becoming more complicated: more officials, more rules, bigger armies. At first this pays off. Later, each extra layer costs more and helps less, until the whole thing can't pay for itself and falls apart.

It's a well-known theory that's rarely tested with numbers. So I tried.

**My model looked great at first. Then I tested it harder, and the theory didn't survive.** This README is mostly about how that happened, because it's an easy mistake to make.

## The data

A group of historians has built **Seshat**, a database that describes past societies century by century: how many people, how many levels of government, what kind of army. I used 1,472 entries from 35 parts of the world.

**What counts as a collapse?** I didn't want to pick famous ones, like Rome, because then I'd find what everybody already believes. Instead I used Tainter's own words, "a rapid, significant loss of complexity", and turned them into a rule: complexity has to fall a lot, and quickly.

From Tainter's theory I made 25 warning signs, such as "costs are rising faster than benefits". A model then looked at 300 years of history and predicted whether a collapse would follow in the next 200.

## The exciting result

I tested it on parts of the world it had never seen. It scored **0.81**, where 0.5 is guessing and 1 is perfect. With shuffled data, the score almost never went above 0.62.

Many projects would stop here.

## Trying to break it

**Test 1: can something simpler do the same?** I took one single number: how complex is the society right now? That alone scored **0.86**. It beats all 25 of my clever warning signs together.

**Test 2: does it work on nonsense?** I made fake histories that wander up and down at random, with no Tainter in them at all. The model scored **0.78** on those.

Why? Think about it: collapse *means* losing complexity. Only complex societies have much to lose. So "complex societies collapse more" is partly true by definition, like saying that only people with money can lose money.

**Test 3: remove that part.** I took out everything that complexity alone explains. The rest of the model scored **0.60**, no better than shuffled data.

**Test 4: use a different definition.** I used 169 crises described by other historians. The warning signs still did no better than guessing.

![How well the model separates collapses from other periods](outputs/figures/roc_loro.png)

## What survived

One thing held up however hard I pushed: **more complex societies have worse crises** when they do have one. It's true even when you compare a region only with itself at other times.

So the size of the fall seems to depend on the height of the tower. How the tower was *managed*, which is what the theory is about, added nothing I could measure.

## Try it yourself

```bash
git clone https://github.com/ralegionc/civilizational-collapse-early-warning
cd civilizational-collapse-early-warning
pip install -r requirements.txt
bash run_all.sh
```

It downloads the data and runs all the steps, including the tests that broke it.

## What it can't tell you

- **It doesn't predict our future.** I also applied the model to today's countries, and that ranking falls apart. Please don't quote it.
- **History has gaps.** We know far more about some places than others.
- **The theory isn't proven wrong.** Tainter wrote about costs and benefits, which nobody recorded in the year 400. I tested it with the stand-ins that exist.

## Finding your way around the code

| File | What it does |
|---|---|
| `pipeline/02_labels.py` | Turns Tainter's definition into a rule |
| `pipeline/03_features.py` | The 25 warning signs |
| `pipeline/04_model.py` | The model and the first tests |
| `pipeline/07_synthetic_null.py` | The fake histories |
| `pipeline/08_crisis_outcome.py` | The other historians' crises |

The files run in order. The last ones are the most interesting.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has all the numbers, and [FINDINGS.md](FINDINGS.md) is the full report. The code is free to use, but the Seshat data may only be used non-commercially.
