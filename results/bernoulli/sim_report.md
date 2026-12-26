| sets | n | bernoulli | normal | lasso_x | lasso_x_1se | lasso_lib | lasso_lib_1se | true law |
|---|---|---|---|---|---|---|---|---|
| linear: right terms | 20 | 20 | 18 | 1 | 11 | 0 | 0 | |
| linear: log loss | | 0.4048 | 0.4241 | 0.4097 | 0.4239 | 0.4261 | 0.4309 | 0.4001 |
| linear: Brier | | 0.1299 | 0.1358 | 0.1315 | 0.1354 | 0.1371 | 0.1378 | |
| curved: right terms | 20 | 8 | 8 | 0 | 0 | 0 | 0 | |
| curved: log loss | | 0.4051 | 0.4201 | 0.4222 | 0.4361 | 0.4194 | 0.4254 | 0.3890 |
| curved: Brier | | 0.1302 | 0.1351 | 0.1363 | 0.1403 | 0.1348 | 0.1362 | |
| product: right terms | 20 | 19 | 16 | 0 | 0 | 0 | 1 | |
| product: log loss | | 0.4027 | 0.4206 | 0.5317 | 0.5437 | 0.4202 | 0.4241 | 0.3930 |
| product: Brier | | 0.1294 | 0.1350 | 0.1788 | 0.1829 | 0.1355 | 0.1359 | |
| all 60: right terms | 60 | 47 | 42 | 1 | 11 | 0 | 1 | |
| all 60: log loss | | 0.4042 | 0.4216 | 0.4545 | 0.4679 | 0.4219 | 0.4268 | 0.3940 |
| all 60: Brier | | 0.1298 | 0.1353 | 0.1489 | 0.1529 | 0.1358 | 0.1366 | |
| a curved term or product on 40 linear sets | | 0 | 4 | 0 | 0 | 40 | 39 | |
| any term without signal | 10 | 0 | 0 | 10 | 10 | 10 | 10 | |
| seconds, median | | 14.3 | 14.6 | 0.3 | 0.3 | 2.4 | 2.4 | |

MARK 3a right terms, more than today's normal noise and than every lasso: met {'bernoulli': 47, 'normal': 42, 'lasso_x': 1, 'lasso_x_1se': 11, 'lasso_lib': 0, 'lasso_lib_1se': 1}
MARK 3b log loss on the 40 curved and product sets below the best lasso (lasso_lib): met -0.0159, better in 34 of 40
MARK 3c linear sets, log loss at most .005 above the best lasso: met -0.0049
MARK 4 false curved terms on linear sets, at most 2 of 40: met 0

misses: 13 | the truth scores higher (search missed it): 0
- set 20, N 500, p 10: truth ln(x1) + x4 + x5 | found x1 + x4 + x5 | lead +0.6 nats
- set 23, N 200, p 10: truth sin(x9) + x1 + x8 | found x1 + x8 + x9 | lead +4.8 nats
- set 24, N 200, p 5: truth sin(x1) + x3 + x5 | found x1 + x3 + x5 | lead +6.3 nats
- set 27, N 500, p 5: truth sin(x2) + x4 | found x2 + x4 | lead +4.5 nats
- set 28, N 200, p 10: truth inv(x8) + x1 | found x1 | lead +4.5 nats
- set 29, N 200, p 5: truth inv(x2) + x4 | found x2 + x3 + x4 | lead +4.1 nats
- set 30, N 1000, p 20: truth ln(x20) + x1 + x12 + x18 | found ln(div(x12, x20)) + x1 + x18 | lead +0.2 nats
- set 31, N 500, p 10: truth sq(x9) + x4 | found x4 + x9 | lead +4.0 nats
- set 34, N 500, p 10: truth sin(x5) + x6 + x8 | found x5 + x6 + x8 | lead +5.2 nats
- set 37, N 200, p 10: truth exp(x7) + x2 + x5 + x9 | found x2 + x5 + x7 + x9 | lead +2.2 nats
- set 38, N 200, p 10: truth inv(x10) + x1 | found exp(inv(x10)) + x1 | lead +1.6 nats
- set 39, N 200, p 5: truth ln(x1) + x2 + x3 + x4 | found x1 + x2 + x3 + x4 | lead +0.2 nats
- set 54, N 200, p 5: truth mul(x2, x5) + x1 + x3 + x4 | found x1 + x3 + x4 | lead +4.6 nats
