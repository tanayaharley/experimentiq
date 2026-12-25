# ExperimentIQ

**Did the change work, can you trust the answer, and what should you do?**

ExperimentIQ analyzes A/B tests and turns them into a decision: ship, do not ship, keep running, or
investigate the data. Its statistics are checked by simulation, then applied to a real 64,000-customer
email experiment.

## The real experiment

A retailer randomly sent past customers a men's merchandise email, a women's one, or nothing, and tracked
them for two weeks ([Hillstrom, 2008](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)).
The [analysis plan](docs/analysis_plan.md) was written before the data was downloaded.

**Decision: send the men's email.** Extra sales per 1,000 customers, compared with no email:

| Email | Extra sales (95% interval) | Site visits | Purchase rate |
|---|---|---|---|
| **Men's** | **$767 ($483 to $1,052)** | 10.6% → 18.3% | 0.57% → 1.25% |
| Women's | $423 ($167 to $678) | 10.6% → 15.1% | 0.57% → 0.88% |

All six results hold after correcting for multiple tests. Compared directly, the men's email earned $345
more per 1,000 ($32 to $658, p = 0.031), but that comparison was not in the plan and needs a follow-up test.
[Read the decision memo](docs/decision_memo.md).

## Why trust the statistics

Each check simulates 10,000 tests where the true answer is known (5,000 for real customers) and runs them
through the same code.

| Check | Observed | Expected |
|---|---|---|
| False positives when nothing changed (4 kinds of metric) | 4.7% to 5.1% | 5% |
| False positives between random halves of the real no-email group | 4.8% | 5% |
| 95% intervals that contain the true effect (6 kinds) | 94.6% to 95.4% | 95% |
| Real effects detected at the planned sample size | 80.5%, 80.6% | 80% |

Two mistakes the tool guards against, measured the same way:

- **Peeking.** Checking a no-effect test 14 times and stopping at the first "significant" result gives false
  positives 22% of the time, against 4% with one look.
- **Testing many metrics.** With four no-effect tests, at least one looks significant 19% of the time. With
  the Holm correction it is 5%.

## What it does

| Step | Method |
|---|---|
| Is the data sound? | Sample ratio check, balance before the test, missing values |
| How big is the effect? | Welch t-test, two-proportion z-test, intervals for absolute and relative change, Cohen's d and h |
| Can the noise be reduced? | CUPED, using the customer's behavior before the test |
| Several tests? | Holm correction, separately for primary, secondary and guardrail metrics |
| Different for some customers? | Tests whether subgroup effects differ from *each other* |
| What should we do? | Explicit rules: trust first, then harm, then gain |
| How long should a test run? | Sample size, detectable effect, power, duration in whole weeks |

**CUPED did not help on the real data.** In simulation it removes 36% of the variance, exactly as theory
predicts. Here it removed 0.04%, because a year of past spending says almost nothing about the next two weeks.

## Run it

Needs Python 3.11+.

```bash
make setup
make data      # 4 MB, checksum verified
make analyze   # results and decision memo
make app       # http://localhost:8501, also accepts your own CSV
make test
make validate  # about 2 minutes
```

## Limitations

- Fixed-length tests only. There is no sequential method that allows valid early stopping.
- Assumes one row per customer and that customers do not influence each other.
- The email data has no costs, unsubscribes or long-term sales, so the decision rests on two weeks of revenue.
- The dataset is public with no stated license. It is downloaded, not redistributed.

[Design decisions](DECISIONS.md) · [Raw results](results/)
