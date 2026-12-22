# Plan: the search of `synthesis` + the model of `one-framework` (Bg)
**Not carried out: Bg failed its fresh mark.**

Only if both fresh tests pass. Nothing is merged yet. Both branches start from speed 0de6748; one-framework still has one file (`graph_eml.py`), synthesis has the split `model.py` + `infer.py`. So: take synthesis as the base and carry the model over by hand; a `git merge` would conflict on the whole file.

## What goes where
| file | from | change | lines now -> after (estimate) |
|---|---|---|---|
| model.py | one-framework | shape price (`shape`, `sbits`, `nfill`, `lset`, `lpset`) replaces `bits` as the prior; `lev(top, r, J, v, K)` with the scale grid replaces `lev(rss, d)`; `lprior` | 116 -> ~145 |
| linear.py | one-framework | unchanged | 0 -> 106 |
| infer.py, chains | one-framework | fast prior tables `cnt`, `pr0`, `pr1`, `pr2` in `nbr`, `tables`, `deep`; `pre` at the best scale | +25 |
| infer.py, peel | synthesis | four places that know the price or the evidence (below) | +-5 |
| infer.py, `fast` | both | linear engine first, then peel, then chains; peel replaces the gate `beyond` and its library scan | -25 |
| answer.py, bench_unified.py | one-framework | dense linear answers (`predict`) | +15 |
Total about 586 -> 740 lines with linear.py (one-framework alone: 568).

## Where they collide
1. **Price inside peel.** `simple`, `pick` and `path` use `bits([tree])`; the context cost uses `BITS + LZ`. Under the shape code the first tree of a shape and its copies cost differently, so the fast price must depend on what is already in the equation (`price(e, p)` for a new shape, `lset(n + 1) - lset(n)` for a copy). That is the only change with theory in it: `solve` adds terms one by one, so its penalty vector becomes a function of the chosen set.
2. **Evidence inside peel.** `guess` calls `lev(rss, d)`; it needs the Jacobian form. `cost` charges 1/2 log N per coefficient; with an estimated scale the charge is smaller, so more terms will be proposed. The exact score still decides.
3. **Two entry gates.** one-framework starts the graph search only if one nonlinear root beats the linear answer by 3 nats; synthesis always runs peel and uses the 3 nats only for the chains. Keep the second: a product plus two linear terms can lose alone and win together (752029).
4. **Dense linear answers** have no graph state: peel starts from the sparse MAP, and the dense answer competes at the end by evidence (as in Bg). A law plus a dense background stays uncovered.
5. `adopt` raises a state's evidence to the best optimum found. one-framework's stored rows assume fixed starts, so its old scores do not have to reproduce to the digit where the found optimum is better.

## What has to be tested again
- check_shape (price against brute force), check_v2 (detailed balance, kernel, mixing, peel scores), linear.py's checks against enumeration.
- sanity (80 of 80) and core_linear's development cells (the linear goal).
- One new frozen test, seeds not used by either branch, three arms at equal time: synthesis alone, one-framework Bg alone, both. Marks as before; p > N reported separately.
- Expected interaction, to be checked and not assumed: cheaper repeated shapes help sums of equal terms (norm in 3D) both in price and in search; more proposed terms at small N could cost right answers on p > N.
