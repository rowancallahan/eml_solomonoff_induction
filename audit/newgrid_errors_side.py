"""Sensitivity of newgrid_errors.py: the same tests without the cases where METHOD failed or ran over 121 s (side number, favours METHOD); and the cases that carry each difference.  usage: newgrid_errors_side.py METHOD"""
import sys, newgrid_errors as N, leads as L
m = sys.argv[1]; bad = {(s, k) for s in N.N for k, r in N.M[s, m].items() if r["status"] != "ok" or r["secs"] > 121}; print("failed or late:", sorted(bad))
for s in N.N:
    A = N.M[s, m]; K = [k for k in A if (s, k) not in bad]
    for c in ("in", "ex"):
        for b in N.RIVALS:
            if len(Q := N.M[s, b]) != N.N[s]: continue
            d = {k: (N.E(A[k], c, True), N.E(Q[k], c, b == "combined")) for k in A}
            if any(None in v for v in d.values()): print("cut rows:", s, b); continue
            f, g = (L.error({k: d[k][0] for k in q}, {k: d[k][1] for k in q}, s) for q in (A, K))
            if f["verdict"] != g["verdict"]: print(f"{s} {c} {b}: {f['verdict']} -> without them {g['verdict']} {g['diff']:+.2g} [{g['lo']:+.2g}, {g['hi']:+.2g}]")
            if f["verdict"] == "behind" or b == "combined" and abs(f["diff"]) > .005: print(f"   {s} {c} {b} {f['diff']:+.3g} carried by", [(k[0][:28], k[1], f"{x:.2g}", f"{y:.2g}") for k, (x, y) in sorted(d.items(), key=lambda q: -abs(q[1][0] - q[1][1]))[:6]])
