"""Rows of raw_abc.py in the fields of vasst_lost.py (arm old / half / own; noise and n_scored of the reported fit).   python raw_abc_export.py IN OUT LAW .."""
import json, sys
R = [r for r in map(json.loads, open(sys.argv[1])) if r["key"].split("/")[0] in sys.argv[3:]]; assert len(R) == 45 * len(sys.argv[3:]) == len({(r["key"], r["arm"]) for r in R})
open(sys.argv[2], "w").write("".join(json.dumps(r | dict(arm=dict(A="old", B="half", C="own")[r["arm"]], noise=r["picked"]["noise"], n_scored=r["picked"]["n_scored"])) + "\n" for r in R))
