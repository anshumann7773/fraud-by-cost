# Fraud by cost

**A fraud model can find 9 of 10 frauds, be right in 96% of all cases, and still cost twice as much as having no model.**
This project measures fraud detection in euros, on 283,726 real card payments, and shows where the money gets lost.

**[Try it in your browser](https://anshumann7773.github.io/fraud-by-cost/)**

[![All payments by amount and suspicion, with the line above which they are blocked, and the bill](docs/page.jpg)](https://anshumann7773.github.io/fraud-by-cost/)

## The bill

Missing a fraud costs its amount, plus €20 for handling the complaint. Stopping a good customer costs €10. These are my
assumptions, and you can change them. The test is the second day of the data: 139,490 payments, 201 of them frauds.

The same logistic regression each time, trained with class weights, as many tutorials recommend:

| What it does with its scores | Frauds caught | Good customers stopped | Cost |
|---|---:|---:|---:|
| Block nothing | 0 | 0 | €30,142 |
| Block everything above 50% | 182 | 5,120 | **€58,120** |
| Block if the expected loss is larger than €10 | 191 | 28,452 | **€284,899** |
| The same, after calibration | 154 | 163 | **€11,991** |
| One threshold, chosen on earlier payments | 157 | 94 | **€11,476** |

Class weights make the model shout. It expects 12,650 frauds, and there are 201. The *order* of its scores is good, so a
well-chosen threshold works. But whoever reads the scores as probabilities pays for it. **Calibration** repairs that: a second,
tiny model learns what the scores really mean. After it, the model expects 235.

## What did not work

I expected the rule that looks at each amount to win: a suspicion of 5% matters for €900 and not for €3. In theory it is the
best rule, if the probabilities are true.

| Model | One threshold | By amount, calibrated | By amount cheaper in |
|---|---:|---:|---:|
| Logistic regression | **€13,807** | €14,291 | 12% of resamples |
| Logistic regression, weighted | **€11,476** | €11,991 | 6% |
| Boosted trees | €12,679 | **€11,506** | 100% |
| Extra trees | **€10,942** | €12,148 | 15% |

It won with only one of four models. With 201 frauds, a few large ones decide the total. The best result, €10,942, could just as
well have been anything from €6,272 to €16,155 (90% of resamples), so I can't tell you which model is the best. I can tell you that
all of them, used with care, save more than half of the loss.

## Three ways to fool yourself

The same boosted trees, tested in four ways:

| How it is tested | Average precision |
|---|---:|
| Learn from the past, test on the future | 0.780 |
| Shuffle all payments, then split | 0.867 |
| Invent frauds (SMOTE) to get 50%, shuffle, then split | 0.999 |
| Invent frauds in the past only, test on the future | 0.778 |

The third row is in countless notebooks. The test then contains invented neighbours of frauds that the model has learned from,
and half of it is fraud instead of 0.12%, which alone makes the number larger. The last row shows what inventing frauds is
really worth here: nothing.

And accuracy? Blocking nothing is right in 99.86% of all cases.

## The answers come late

A bank hears about a fraud when the customer complains. So I let the models learn only from payments that are old enough
(`fraud/delay.py`). Each of them uses its best threshold from the past:

| The bank hears about a fraud | Logistic regression, weighted | Boosted trees |
|---|---:|---:|
| at once | €11,476 | €12,679 |
| 6 hours later | €11,869 | €14,428 |
| 12 hours later | €12,187 | €14,879 |
| 18 hours later | €13,576 | €16,049 |

With 18 hours, the extra cost is €460 to €3,629 and €1,223 to €5,820 (90% of resamples). Part of that is simply less data to
learn from. Real delays are weeks, and two days of data can't show those.

## How the test works

- **Only the past.** The second day is cut into four windows of six hours. For each one, the model learns from everything
  before it.
- **Thresholds and calibration also come from the past**, with scores of payments that the scoring model hadn't seen.
- **Copies are removed.** 1,081 payments appear more than once.
- **Ranges** come from 2,000 resamples of the payments.

`tests/test_honesty.py` guards this. For example, it changes everything in the future and checks that no score moves.

## Run it

```bash
pip install -r requirements.txt
python -m fraud.score       # downloads 151 MB once, then takes about 90 seconds
python -m fraud.report      # the bills
python -m fraud.mistakes    # the three ways to fool yourself
python -m fraud.delay       # what late answers cost
```

The page in `web/` shows all payments of the second day. Draw your own line and read your bill:

```bash
python -m fraud.export && python -m http.server -d web
```

```bash
pip install -r requirements-dev.txt && pytest && node --test tests/web.test.js
```

| File | What it does |
|---|---|
| `fraud/decide.py` | costs, the two rules, calibration. Start here |
| `fraud/score.py` | scores every payment with models that only know the past |
| `fraud/report.py` | the bills and their ranges |
| `fraud/mistakes.py` | testing the wrong way, on purpose |
| `fraud/delay.py` | learning from answers that come late |

To learn the subject with this project, read [docs/study.md](docs/study.md).

## What it doesn't prove

- **Two days are not a year.** Fraudsters change their methods, and nothing here can show how fast a model gets old.
- **The answers come too early.** Except in the table about delays, the models learn from frauds of an hour ago. A real bank
  hears about many of them only weeks later.
- **Small frauds are often tests** of a stolen card, before a large one. Here each payment stands alone, so a missed €1
  looks cheap.
- **Nobody can explain the features.** The bank hid their meaning (V1 to V28), so there are no reasons for a decision.
- The settings of the models were chosen by hand and not tuned. I had seen results from the second day before I
  fixed the way of testing, so treat small differences with care.

## Data

*Credit card fraud detection*, by Worldline and the Machine Learning Group of ULB, from
[OpenML](https://www.openml.org/d/1597). Please cite: A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, *Calibrating
Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015.

The code has the MIT licence. The fonts in `web/fonts` have the SIL Open Font License.

I built this project with the help of an AI coding assistant.
