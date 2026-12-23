# The dense linear hypothesis on the synthetic sparse family, 810,000-810,199

`dense_family.py` on the stored fits of a331ec8 (mild-symbolic, results/mild_decide*.jsonl, mild_states.jsonl.gz). gz = log evidence of dense - log sum over the saved graphs. Details per set: results/dense_family.json.

| dense accepted above | wins | of them <= 8 linear terms | graph's terms right there | error |
|---|---|---|---|---|
| never | 0 | 0 | | .177 |
| 0 nats | 52 | 29 | 30 | .159 |
| 3 | 35 | 14 | 22 | .158 |
| 5 | 29 | 11 | 17 | .157 |
| 10 | 17 | 3 | 10 | .166 |
| 20 | 10 | 1 | 6 | .173 |

Sets with a detectable mild term where dense wins: 7, with 10 such terms; the graph found none of the 10.
