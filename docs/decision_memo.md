# Decision memo: which email should we send?

**Recommendation: send the men's email.** It brought in $767 ($483 to $1,052) of extra sales per 1,000
customers over two weeks, compared with sending nothing. The women's email also worked, with
$423 ($167 to $678). Ranges are 95% intervals.

## Evidence

64,000 past customers were randomly split into three equal groups.

| Email | Metric | No email | Email | Change (95% interval) | Adjusted p |
|---|---|---|---|---|---|
| Mens E-Mail | spend | $0.65 | $1.42 | +117% (+62% to +191%) | <0.001 |
| Mens E-Mail | visit | 10.62% | 18.28% | +72% (+64% to +81%) | <0.001 |
| Mens E-Mail | conversion | 0.57% | 1.25% | +119% (+77% to +171%) | <0.001 |
| Womens E-Mail | spend | $0.65 | $1.08 | +65% (+22% to +123%) | 0.001 |
| Womens E-Mail | visit | 10.62% | 15.14% | +43% (+36% to +50%) | <0.001 |
| Womens E-Mail | conversion | 0.57% | 0.88% | +54% (+23% to +94%) | <0.001 |

Sales use CUPED-adjusted averages. Visits and purchases are raw rates. P-values are Holm-adjusted; intervals
are not.

- **Can we trust the test?** Group sizes match an equal split
  (p = 0.90), and the groups looked alike beforehand.
- **Men's or women's email?** Compared directly, the men's email earned more: $345 ($32 to $658) more per 1,000
  customers, p = 0.031. This comparison was **not in the original plan**, so confirm it
  with a follow-up test.

## Is it worth the cost?

The data has sales but no costs. As a cautious guide, use the low end of the range: the men's email pays off
if its total cost per customer is below $0.48 **times your profit margin**. At a 30% margin,
chosen only as an example, that is $0.14.

## What we do not know

- **Long-term effects.** Two weeks may capture purchases that would have happened later anyway.
- **Annoyance.** There is no unsubscribe or complaint data.
- **Who responds.** The women's email looked stronger for past buyers of women's items, but the difference
  between the two groups could be chance (p = 0.30). Do not target on this yet.
- **Today's customers.** The data was published in 2008.

## Next step

Send the men's email while holding back a random 10% who get none. Track unsubscribes and 90-day sales, and
test the men's email against the women's.
