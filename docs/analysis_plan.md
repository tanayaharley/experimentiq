# Analysis plan: Hillstrom email experiment

Written on 2026-12-25, before the data file was downloaded. The dataset is public and has been analyzed by
others since 2008, so this is a commitment to one method, not a claim that the outcome was unknown.

**Question.** Should the retailer send the men's email, the women's email, or no email?

**Design.** 64,000 customers who bought in the past year, randomly split into three equal groups: men's
merchandise email, women's merchandise email, no email. Outcomes were tracked for two weeks.

| Item | Choice |
|---|---|
| Unit | Customer |
| Primary metric | `spend`: dollars per customer, zeros included |
| Primary comparisons | Each email against no email (2 tests, Holm correction, alpha 0.05) |
| Primary estimate | CUPED-adjusted difference, with `history` (past-year spend) as the covariate |
| Secondary metrics | `visit` and `conversion`, each email against no email (4 tests, own Holm correction) |
| Exploratory | Women's email effect by whether the customer bought women's items before. Labelled exploratory whatever it shows |

**Checks before reading any result.**
1. Sample ratio: chi-square against an equal split. Stop if p < 0.001.
2. Balance: standardized difference in `history` and `recency` below 0.05 between every email group and control.
3. False positive rate of the spend test on this very skewed metric, measured by repeatedly splitting the
   control group into two random halves.

**Decision rule.** Recommend an email if its adjusted p-value is below 0.05 and its 95% interval for extra
spend per customer is above zero. Report the break-even cost per email, because the data has no cost column.

**Known gaps.** No unsubscribe or complaint data, so there is no guardrail metric. Two weeks says nothing
about long-term effects.
