# Study guide

It takes an evening. Open the page first (`python -m http.server -d web`) and press the three buttons from top to bottom.

## 1. The problem

Of 1,000 payments, fewer than 2 are frauds. Two things follow:

- **Accuracy is useless.** "Never a fraud" is right in 99.86% of all cases.
- **A small error rate is a large number.** The weighted model stops 3.7% of good customers. That sounds small, but it is
  5,120 people for 182 frauds.

## 2. The words

| Word | Question it answers | Weighted model at 50% |
|---|---|---:|
| Recall | How many of the frauds do we catch? | 182 of 201 = 91% |
| Precision | How many of the blocked payments are frauds? | 182 of 5,302 = 3.4% |
| Average precision | How good is the order of the scores, over all thresholds? | 0.765 |
| ROC AUC | Does a fraud get a higher score than a good payment? | 0.979 |

ROC AUC looks wonderful here and hides the problem, because it compares with the huge number of good payments. Average
precision doesn't.

## 3. From a score to a decision

If a payment is a fraud with probability `p`:

- letting it through costs `p × (amount + 20)` on average
- blocking it costs `(1 − p) × 10` on average

Block if the first is larger. That is one line of code, `by_amount` in `fraud/decide.py`.

**Do this by hand:** p = 5%. What do you do with a payment of €100? And of €500?
(€6.00 against €9.50: let it through. €26.00 against €9.50: block it.)

## 4. Why calibration

The rule above does arithmetic with `p`, so `p` has to be true. Class weights tell the model that frauds are hundreds of times more
important. It then behaves as if they were hundreds of times more common, and its 50% may really be 0.2%.

Calibration compares old scores with what really happened and learns a correction. Here it is a straight line between
log-odds (Platt scaling), so two numbers are enough. It never changes the order of the scores of a window, only their meaning.

**Do this:** on the page, choose "Look at the amount too" and switch between the two kinds of probabilities. Watch the dots.

## 5. Why testing is the hard part

Read `fraud/mistakes.py`. Then explain to somebody:

- why shuffling helps the model (it learns from payments a few seconds before and after the ones it is tested on)
- why inventing frauds *before* splitting is cheating
- why `score.py` cuts the past into blocks before it learns a threshold (a model is too sure about payments it has seen)

## 6. Questions people ask

**Which model is the best?**
I can't say with 201 frauds. The ranges overlap. The way the scores are used mattered far more than the model: from €11,476
to €284,899 with the same one.

**Your clever rule lost against a simple threshold. Why?**
It is the best rule only if the probabilities are true. For large, rare amounts there are too few frauds to learn that. One
threshold needs less knowledge, so less can go wrong. A test with artificial, perfectly true probabilities confirms that the
rule itself is right.

**Why not SMOTE?**
I measured it: 0.778 instead of 0.780. It also distorts the probabilities, like class weights.

**Where do €10 and €20 come from?**
They are assumptions. Ask the business, and then run it again with their numbers.

**What would you do with more data?**
Look at a customer's history: is this amount, country or time unusual *for this person*? Real systems get most of their
strength from that. Then I would wait for late complaints before learning, and watch the calibration every week.
