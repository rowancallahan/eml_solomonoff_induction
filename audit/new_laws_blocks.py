"""The old random-law generator (new_laws.py, unchanged, 58fcd268) on new seed blocks: development 870,000-870,999 (open), test 880,000-880,359 (sealed until a version is frozen).  Side test; target: close to PySR and Operon in error.
usage: new_laws_blocks.py dev FILE N0 N (N laws from 870,000 + N0; about 20-30 s per law on 4 cores) | FROZEN=hash new_laws_blocks.py save FILE"""
import os, sys, json, numpy as np, new_laws as NL
DEV, TEST = range(870_000, 871_000), range(880_000, 880_360)
if __name__ == "__main__":
    c, f, *n = sys.argv[1:]; assert c == "dev" or c == "save" and os.environ.get("FROZEN"), "test seeds are sealed until a version is frozen"; S = DEV[int(n[0]):int(n[0]) + int(n[1])] if c == "dev" else TEST; NL.DEBUG = S; B = NL.build(S)
    np.savez_compressed(f, **{f"{D['meta']['seed']}_{k}": D[k] for D in B for k in ("X", "y", "Xt", "ft", "Xe", "fe")}); json.dump([dict(D["meta"], truth=D["truth"], sha256=NL.digest(D)) for D in B], open(f + "_truths.json", "w")); print(len(B), "laws")
