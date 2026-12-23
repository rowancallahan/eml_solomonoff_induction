# main-next: the combined candidate (be9cfad8) with w = 1/2, as plain code
notes/main_next.patch applies to a331ec8. Owner's decision of 23 December, 23:26 UTC. Not merged, not frozen, no sealed test.
- w (Model, fast) is the prior share of plain inputs among the roots, default 1/2. The t, s, c knobs and the switches scan, keep, cheap are gone.
- **Limit for w other than 1/2:** infer.build prices the inputs outside its pool's vs at 1 + log2 p bits, which is their price only at w = 1/2 (at w = .115 it is 2.1 bits too cheap, as in a331ec8). It shapes proposals only; scores and the target are exact for every w. Found by the auditor, left as it is.
