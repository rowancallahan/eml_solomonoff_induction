"""BMS on the classic benchmark: python fm_bms.py run   (resumable, appends to results/fm_bms_classic.jsonl)
Budget per run: 120 s wall (all 240 runs) + 600 s on the 40 equations at noise 0.01 seed 0. Reuses the 40 existing 120 s runs (noise .05, seed 0)."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, json, multiprocessing as mp
import baselines_fm as F, bench_classic as BC
OUT = "results/fm_bms_classic.jsonl"

def job(a):
    b, name, lvl, seed = a
    F.METH["bms"] = lambda X, y: F.m_bms(X, y, budget=b)
    return json.dumps(json.loads(F.job_classic(("bms", name, lvl, seed))) | dict(budget=b))

def key(r): return (r["budget"], r["target"], r["noise"], r["seed"])

def run():
    assert os.path.isdir(F.BMS_DIR)
    if not os.path.exists(OUT):
        with open(OUT, "w") as f:
            for r in F.load("results/fm_classic.jsonl"):
                if r["method"] == "bms": assert (r["noise"], r["seed"]) == (.05, 0); f.write(json.dumps(r | dict(budget=120)) + "\n")
    done = {key(r) for r in F.load(OUT)}
    jobs = [(120, n, l, s) for s in range(3) for l in BC.LVL for n in BC.T] + [(600, n, .01, 0) for n in BC.T]
    jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(4) as pool, open(OUT, "a") as f:
        for line in pool.imap_unordered(job, jobs): f.write(line + "\n"); f.flush()

if __name__ == "__main__": run()
