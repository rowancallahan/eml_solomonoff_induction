import torch, VaSST as V
torch.manual_seed(0); X = torch.rand(1800, 3) + torch.tensor([0., 2., 4.]); y = X[:, 0]**2 - X[:, 1] + X[:, 2]**2 / 2; one = torch.ones(1800)
def score(T, d): return float(V.log_marginal_likelihood_blr(y.to(d), torch.stack(T, 1).to(d), V.BLRHyperparams(torch.zeros(4, dtype=d), 10 * torch.eye(4, dtype=d), 2., 2.), 1e-3))
for name, T in dict(right=[one, X[:, 0]**2, X[:, 1], X[:, 2]**2], repeated=[one, X[:, 2], X[:, 2], X[:, 0]]).items():
    print(name, "float32", round(score(T, torch.float32)), "float64", round(score(T, torch.float64)))
