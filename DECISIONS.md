# Decisions

| # | Choice | Why | Rejected |
|---|---|---|---|
| 1 | Write the analysis plan before downloading | Prevents choosing the metric or test that looks best | Exploring first |
| 2 | Primary metric is spend per customer, zeros included | It is what the business earns. Average order value would ignore who bought | Conversion rate, spend per buyer |
| 3 | Welch t-test for averages | Does not assume equal variance. On this skewed data its false positive rate was measured at 4.8% | Student's t; Mann-Whitney, which does not test revenue |
| 4 | Newcombe interval for rates | Stays accurate for rare events such as 0.6% conversion | Simple normal interval |
| 5 | Holm, one family per metric role | Controls false positives with more power than Bonferroni, and extra secondary metrics never weaken the primary | One big family, no correction |
| 6 | Validate by simulation, with the production functions | Shows the claims hold, not just that the code runs | Unit tests alone |
| 7 | Report break-even cost, not profit | The data has no cost or margin. Inventing one would invent the result | Assumed return on investment |
| 8 | Test whether subgroups differ from each other | "Significant here, not there" is not evidence of a difference | Reading p-values per subgroup |
| 9 | No early stopping | A valid sequential method deserves its own validation. The tool says "keep running" instead | Unprotected peeking |
| 10 | Verify the download by checksum | The source only offers http | Trusting the connection |
