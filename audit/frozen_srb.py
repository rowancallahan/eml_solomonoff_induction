"""f258d6a on SRBench-54, 1% noise, 600 s, by the audit's strict grade -> results/audit_frozen_srb.jsonl"""
import json, multiprocessing, audit_cells as A
def one(r): return A.final(A.one("synth_600", "srbench1", r["problem"], 0, r | dict(expr=r["equation"], model=r["equation"], exact=r["strict"], solved=r["strict"]), "synthesis:srb54_noise1_f258d6a")) | dict(struct=r["struct"])
if __name__ == "__main__":
    A.has.cache_clear(); R = A.show("synthesis", "srb54_noise1_f258d6a"); assert len(R) == 54
    with multiprocessing.Pool(3) as P: open(f"{A.ROOT}/results/audit_frozen_srb.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in P.imap(one, R)))
