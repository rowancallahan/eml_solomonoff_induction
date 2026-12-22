# Why opening the gate hurts on Poisson-scored draws (development data, sim_rand 3000-3119)

**Cause: all 12 draws where arm G is worse are negative binomial (6 nb2, 6 nb10) scored with a Poisson likelihood.**
Deviance differences are then too large by the dispersion factor (8 to 14,000), so the parameter cost and the prior hardly count,
and a longer equation that fits noise wins. Among the 46 Poisson-scored draws, G is worse on 0 of 12 true Poisson ones
(err .053 -> .015) and on 12 of 34 negative binomial ones (nb2 .713 -> .766, nb10 .602 -> .710).

Method: both arms (with the deadline fix) refitted on the 12 draws to keep full constants; the truth's structure fitted to the same data;
`diag_nb.py`, rows `results/diag_nb.jsonl`. No model code changed, no search with phi.

1. **Dispersion.** mean((y - f)^2 / f) on the training points (f = the true mean) matches the NB value 1 + E[f^2] / (E[f] r): 8.3 to 14,000; median 160.
2. **Truth against the answers (Poisson lp).** The truth's lp is below both arms' answers on 12 of 12, by 30 to 354,000 nats. The posterior prefers wrong equations to the true one; a better search does not help.
3. **Why MSE reaches 1.** 3033, 3049, 3061, 3097 (all exp link): non-finite or astronomically large predictions at a few test points inside the training box; the worst 1% of points carry all the error.
   3042 is the same kind (a prediction 220 x the true maximum). 3056, 3114: 74 and 46 terms, error spread over all points. These are points inside the box, so not extrapolation.
   The metric turns any of these into 1. The lp gain does not come only from a few huge counts: the largest 5% of counts give 13-54% of the deviance gain where it can be defined (3046: negative).
4. **Quasi-Poisson rescoring**, lp_q = -D / (2 phi) - (d + 1)/2 ln N + log prior, one phi per draw for all candidates.

| phi | G above base | base above G | truth above G | truth above base | truth best of three |
|---|---|---|---|---|---|
| 1 (the model) | 9 | 0 | 0 | 0 | 0 |
| Pearson, from the candidate of least deviance | 3 | 6 | 10 | 8 | 8 |
| from the true mean (oracle) | 1 | 8 | 12 | 10 | 10 |

(rows not counted in the first two columns have the same answer in both arms: 3006, 3052, 3078.)
The fitted phi is too small where the least-deviance candidate itself overfits (3042: 15 against 332; 3056: 3 against 35); those are two of the three draws where G stays ahead.

**Limits.** The refits are time-limited and do not all repeat the gate run: on 3006 and 3052 G now returns the base's answer. On 3052 the gate run's G had a *lower* lp than base,
so that one draw is a deadline effect, not a preference of the posterior. A constant phi is not the negative binomial variance f + f^2 / r; a negative binomial likelihood with fitted r would be the model that matches these data.
