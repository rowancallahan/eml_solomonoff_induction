# Draft for the authors of VaSST (not sent to anybody)

We ran VaSST (repository at commit 5111a6b, unchanged; torch 2.16, CPU) on the six equations of the paper (2,000 rows, 90% for training, noise 0, .1 and .2, five repeats: 90 data sets drawn by us) and on other data. Two observations may be useful to you.

**Settings.** Those of appendix H.1: K = 3 trees of depth 3, AdamW, learning rate 5e-5, 2,000 steps, S = 8, clipping at 1, temperatures 1 to .5; then 5,000 sampled structures. Precision float32, as in the example notebook.

**1. The ranking score can fail in float32.** With two identical trees `b_n` in `log_marginal_likelihood_blr` is a small difference of large numbers; it comes out negative, is clamped to 1e-12, and the score gains about 28,000:

    import torch, VaSST as V
    torch.manual_seed(0); X = torch.rand(1800, 3) + torch.tensor([0., 2., 4.]); y = X[:, 0]**2 - X[:, 1] + X[:, 2]**2 / 2; T = torch.stack([torch.ones(1800), X[:, 2], X[:, 2], X[:, 0]], 1)
    for d in (torch.float32, torch.float64):
        h = V.BLRHyperparams(torch.zeros(4, dtype=d), 10 * torch.eye(4, dtype=d), 2., 2.)
        print(d, float(V.log_marginal_likelihood_blr(y.to(d), T.to(d), h, 1e-3)))

It prints about 28,491 and -500 (the exact number in float32 may vary with the machine); the right design (x0^2, x1, x2^2) has 2,823 and 2,887. So the wrong structure is ranked first. In our 90 data sets the top-ranked structure had an impossible score in 32, including all 30 of the two simulated equations. Double precision for the score cures it here; so does `b_n = b0 + (|y - T mu_n|^2 + (mu_n - mu0)' Sigma0^-1 (mu_n - mu0)) / 2` in float32 (checked on this example only).

**2. At these settings training hardly changes the answer.** We compared the trained model with the same model at its start values (same seeds, same 5,000 draws). No parameter moved by more than .1, as expected of 2,000 steps of 5e-5. On the 90 sets the selected three trees were the same in 84 (score in double precision) and 83 (smallest training RMSE); equations found and errors were the same up to rounding. We did not try other learning rates or step numbers, and do not know whether the paper's runs differed from H.1 in some way. Is 5e-5 the value that was used?

**How we graded.** An equation is right if its structure equals the law's with the constants refitted. Since VaSST always returns an intercept and three trees, we also count it as right after dropping summands that move the prediction by less than 1% of its spread. With the score in double precision: 2 of 90 right, 9 after dropping, relative squared error .166. Data, seeds and grader are ours, not the paper's, so these numbers are not a reproduction of its tables, and we did not compare them with those.
