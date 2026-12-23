# New-law test: laws where our error in range is above 0.1 (17) or our search stopped before 10 reference seconds (13)
Exploratory, chosen after the result; the block is used up. Full rows: results/new_law_grades.jsonl.

| seed | error > 0.1 | stopped < 10 s | inputs | ops | our s | ours mse_in | right | PySR pick mse_in | right | Operon pick mse_in | right | law |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 850334 | yes | yes | 1 | 3 | 1.5 | 0.628 | False | 1.5e-06 | True | 6.4e-05 | False | `sin((x1 * square(x1))) + 0.5252498127988271*x1` |
| 850065 | yes | yes | 2 | 5 | 2.2 | 0.519 | False | 4.6e-06 | True | 0.52 | False | `sin(((exp(x1) * (x2 - x1)) + x2)) + 0.5456084020546171*x1` |
| 850290 | yes | yes | 3 | 5 | 4.5 | 0.511 | False | 0.00045 | False | 0.51 | False | `sin(exp(sin((x3 * (x2 * x1))))) + 0.16981543664021725*x1` |
| 850276 | yes | yes | 3 | 5 | 6.3 | 0.51 | False | 8.1e-08 | True | 1.8e-06 | True | `cos(((x3 * cos((x2 + x3))) * x1)) + 0.5425375285159679*x1` |
| 850254 | yes | yes | 4 | 5 | 5.3 | 0.499 | False | 4.4e-06 | True | 0.21 | False | `cos(((cos((x1 - x2)) * x4) + x3)) + 0.5418754976308933*x1` |
| 850330 | yes | yes | 2 | 5 | 1.9 | 0.499 | False | 3.5e-06 | True | 0.63 | False | `(exp(x1) * sin((x1 * (x2 * x1)))) + 26.64427017603269*x1` |
| 850140 | yes |  | 3 | 5 | 47.6 | 0.496 | False | 0.00068 | False | 5.1e-06 | True | `cos((((x2 / 0.328) / x3) * log(x1))) + 0.5433288237004028*x1` |
| 850113 | yes | yes | 3 | 4 | 2.8 | 0.491 | False | 0.49 | False | 0.5 | False | `sin(square(((x1 * x2) + x3))) + 0.5435021321419395*x1` |
| 850090 | yes | yes | 3 | 5 | 1.9 | 0.489 | False | 1.9e-06 | True | 0.48 | False | `(x2 * cos((x1 * (x2 - (x3 + 2.8))))) + 1.64415953184759*x1` |
| 850259 | yes | yes | 2 | 5 | 1.4 | 0.489 | False | 0.35 | False | 0.46 | False | `((x1 - x2) * sin((1.34 * exp(x2)))) + 0.9542431419174902*x1` |
| 850162 | yes | yes | 3 | 5 | 2.9 | 0.479 | False | 0.48 | False | 0.48 | False | `cos((((exp(x3) / x3) - x1) * x2)) + 0.5407160636310765*x1` |
| 850018 | yes |  | 3 | 5 | 60.5 | 0.448 | False | 2.4e-06 | True | 0.45 | False | `(x2 * (sin((x3 * (x3 * x1))) + 0.783)) + 1.8694079887140138*x1` |
| 850110 | yes | yes | 3 | 5 | 3.9 | 0.434 | False | 3.4e-05 | True | 5.3e-05 | True | `sin(((2.48 - x1) - ((x3 - 0.723) * x2))) + 0.5470810845857896*x1` |
| 850174 | yes |  | 3 | 4 | 27.0 | 0.401 | False | 0.19 | False | 0.28 | False | `cos(square(((x2 + x3) / x1))) + 0.5306083721658089*x1` |
| 850054 | yes |  | 1 | 3 | 111.1 | 0.363 | False | 6.9e-06 | True | 1.5e-05 | True | `sin((exp(x1) * 0.578)) + 0.5549995800276575*x1` |
| 850005 | yes |  | 3 | 5 | 113.5 | 0.285 | False | 0.032 | False | 2.3e-05 | True | `(cos((((x1 + x2) / x1) - x2)) / x3) + 0.31565785452898476*x1` |
| 850283 | yes |  | 3 | 4 | 79.7 | 0.173 | False | 6.6e-06 | True | 1.5e-05 | True | `cos((((x2 - 0.401) / x1) * x3)) + 0.5433159191920209*x1` |
| 850320 |  | yes | 2 | 5 | 6.5 | 0.0017 | False | 7.6e-05 | False | 0.00067 | False | `((x1 / ((1.05 + x1) / x2)) - (x2 * x1)) + 3.44890669393311*x1` |
| 850318 |  | yes | 4 | 4 | 9.8 | 2.71e-05 | True | 5.3e-06 | True | 2.8e-05 | True | `(x4 + (((x2 * x1) - x2) - x3)) + 3.7883941323472787*x1` |
