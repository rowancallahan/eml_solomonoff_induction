# Small effects of every input beside our equation, on the open real development sets
**Marks, written before any result of this comparison** (from the coordinator). Data: the 103 measured development sets, 101 of them loadable here (yacht and auto_mpg are not); the 21 former TEST sets are left out until the owner releases them. Stored equations (a331ec8), no new search.
Arms: A today's equation; B A + background after the search (true-sampler 79182506); C the "many small effects" line instead of the equation where it leads; D the average over linear equations; E A + D fitted to the residuals of A; F lasso on x.
1. B better than A over all sets: 80% interval of the paired difference in squared error (cap 1 per set) excludes 0.
2. At most 50 inputs: B at most .005 worse than A.
3. More than 50 inputs: the gap of B to F at most half the gap of A to F.

C, D and E carry no mark. **Known beforehand:** on 16 of the wide sets I have already seen A, D, F and a C with a slightly different threshold (notes/real_loss.md); B and E have not been run on any real set. B can act only under normal noise with linear output; elsewhere it is A.
