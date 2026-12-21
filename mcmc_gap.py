"""Search or posterior failure? log posterior of the true state minus the best state visited by one PT chain (20 s)."""
import json, numpy as np, mcmc_bench as MB, mcmc_eml as M
TRUE = {"KE+PE m v^2/2 + m g h": (frozenset({('m', ((1, 1.0), (2, 2.0))), ('m', ((1, 1.0), (3, 1.0)))}), "id"),
        "T4a depth-4 tree": (frozenset({(1, ((1, (0, 0)), ((1, 0), (1, 0))))}), "id")}
for name, (S, link) in TRUE.items():
    for lev in MB.LEVELS:
        X, y, Xg, fg = MB.data(name, lev, 0)
        for variant in ("prior", "dd"):
            lib = MB.lib_for(X) if variant == "dd" else None
            pr = M.Problem(X, y, dict(trees=lib["trees"], Phi=lib["Phi"]) if lib else None)
            assert MB.is_true((S, link), Xg, fg)
            ch = M.run_chain(pr, 20, 0); best = max(ch["rep"].values(), key=lambda r: r[2])
            truth = pr.lml(S, link)[0] + M.log_post(pr, S, link, 0.0)
            print(json.dumps(dict(target=name, level=lev, variant=variant, truth=round(truth, 1), best_visited=round(best[2], 1),
                                  gap=round(truth - best[2], 1), best_is_true=MB.is_true(best, Xg, fg), sweeps=ch["sweeps"])), flush=True)
