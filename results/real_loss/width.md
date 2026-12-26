| n/p | sets | A | D | F | A - F [80%] | A - F without its largest set | D - A [80%] |
|---|---|---|---|---|---|---|---|
| 0 to 1 | 5 | 0.607 | 0.515 | 0.510 | +0.099 [+0.039, +0.153] | +0.061 (riboflavin) | -0.093 [-0.135, -0.048] |
| 1 to 5 | 14 | 0.558 | 0.447 | 0.434 | +0.122 [+0.082, +0.166] | +0.101 (kc1-numeric) | -0.108 [-0.155, -0.071] |
| 5 to 10 | 9 | 0.743 | 0.695 | 0.674 | +0.068 [+0.031, +0.107] | +0.048 (perfume-prices-europe-20) | -0.047 [-0.093, -0.004] |
| 10 to 30 | 20 | 0.506 | 0.493 | 0.486 | +0.019 [-0.018, +0.058] | +0.001 (baseball-hitter) | -0.013 [-0.049, +0.023] |
| 30 to 100 | 30 | 0.500 | 0.625 | 0.624 | -0.120 [-0.180, -0.073] | -0.095 (visualizing_ethanol) | +0.121 [+0.075, +0.181] |
| 100 to 1e+09 | 23 | 0.591 | 0.663 | 0.655 | -0.062 [-0.099, -0.032] | -0.051 (ctr23_airfoil_self_noise) | +0.070 [+0.040, +0.107] |
rank correlation of A - D with n/p: -0.46
rank correlation of A - D with p: -0.30
rank correlation of A - D with n: -0.26

| cut | 0 | 1 | 2 | 3 | 5 | 7 | 10 | 15 | 20 | 30 | 50 | 100 | 1e+09 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| error, all | 0.557 | 0.552 | 0.545 | 0.543 | 0.537 | 0.537 | 0.533 | 0.526 | 0.524 | 0.530 | 0.548 | 0.567 | 0.584 |
cut chosen on the other 100 sets: {20.0: 101} error 0.524, minus A -0.032 [-0.043, -0.022], minus F -0.050 [-0.072, -0.033]
cut 10: 0.533, minus A -0.024 [-0.034, -0.015], p > 50 0.550, p <= 50 -0.008 [-0.015, -0.003], n/p < 10 minus F +0.013 [+0.005, +0.022], sets switched 28
largest gains and losses of cut 10: [('kc1-numeric', 1.4, -0.468), ('perfume-prices-europe-2026', 7.4, -0.23), ('pollution', 3.2, -0.206), ('ames_housing', 4.7, -0.202), ('ASP-POTASSCO-regression', 8.5, -0.196), ('riboflavin', 0.0, -0.19), ('QSAR-TID-10811', 1.2, -0.171), ('Acute_Myeloid_Leukemia', 0.3, -0.165), ('pubexpendat', 6.4, 0.001), ('Mercedes_Benz_Greener_Manu', 3.5, 0.009), ('cellulose', 0.1, 0.013), ('bristle3', 1.8, 0.021), ('tecator', 1.6, 0.035), ('baseball-pitcher', 9.4, 0.165)] 
without the 3 largest gains: -0.0157
cut chosen on a random half, gain on the other half: mean -0.0312, worse than A in 0% of 400 splits
