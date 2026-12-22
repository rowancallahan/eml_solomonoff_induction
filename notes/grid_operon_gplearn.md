# Grid cells: Operon and gplearn (`grid_run.py`, rows `results/grid_<package>_<suite>.jsonl`)

| cell | exact | note |
|---|---|---|
| Operon fair_term | 58/120 | BIC 10, sd = 1 15, truth anywhere on the front 70 |
| Operon random | 31/102 | BIC 12, sd = 1 28, front 59 |
| gplearn poisson | 0/48 | |
| gplearn new_forms | 29/210 | |
| gplearn fair_term | 0/120 | |
| gplearn random | 1/102 | |
| gplearn srbench noise 0 | 7/54 | 26 rows with no answer from the SRBench check |
| gplearn srbench noise 0.01 | 7/54 | 23 rows with no answer from the SRBench check |

- Operon: rand_base settings; final pick = `operon_pick.py` (branch grid-audit) on the stored front; 120 s x host_factor, 4 processes, 1 thread. No timeouts.
- The selection rule was changed twice after results had been seen (MDL at sd 1 -> BIC -> MDL at estimated sd). Earlier runs: `*_mdl1.jsonl`.
- Operon new_forms is run by another session; `*_bic_partial.jsonl` holds 4 rows from a stopped run.
- gplearn outside srbench: bl_grid settings (1000 x 20 generations, seed 0), about 10 s of the 120 s budget. `*_3dec.jsonl` = same fits printed with 3 decimals, same counts.
- gplearn srbench: `srbench.m_gplearn`, 600 s, no host factor. "No answer" (`check_timeout`) = sympy check over 60 s or crashed; counted unsolved.
  `srbench.py` blocks for ever on a crashed check; the wrapper in `grid_run.py` does not. 3 rows lost that way were rerun (originals in `*_hung.jsonl`).
