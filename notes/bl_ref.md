# Reference baselines (bl-ref) — BLOCKED, no reruns yet
| step | result |
|---|---|
| Miniconda into $HOME/miniconda (repo.anaconda.com installer, downloaded fine, 200 OK) | install **denied by the session's auto-mode permission check**; not retried, not worked around. Blocks r-base, r-susier, r-boomspikeslab, sissopp, julia. |
| `pip install pysr` 2.7.3 (+ juliacall 0.9.36, juliapkg 0.1.28) | installed |
| PySR first run (Julia bootstrap) | proxy refused host `julialang-s3.julialang.org:443` (403). Julia not installed, so PySR cannot run. |
Needed from the owner: allow Miniconda install (or allow `julialang-s3.julialang.org`, plus conda-forge via an approved install route). No results, tables or port-vs-reference comparison exist yet; baselines_fm.md still holds the ports.
