# One Fluid job = one piece of the GPU pilot: check on the real GPU, then arms 2 and 1 on laws K of N.   usage: python job.py K N [arms, default 2,1] [seconds, default 600]
import json, os, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); K, N, A, S = (sys.argv[1:] + ["2,1", "600"][len(sys.argv) - 3:])[:4]; O = f"{H}/out"; os.makedirs(O, exist_ok=True); t = time.time()
env = dict(os.environ, CODE=f"{H}/code", GAUDIT=f"{H}/gaudit", PYTHONUNBUFFERED="1"); P = [sys.executable, f"{H}/diag/gpu_pilot.py"]; run = lambda *a: subprocess.run([*P, *a], cwd=H, env=env, check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], check=True); K == "0" and run("check", "--device", "cuda")  # the trial job passed the check on this GPU model
for k in A.split(","): run("run", "--arm", k, "--device", "cuda", "--seconds", S, "--shard", f"{K}/{N}", "--out", f"{O}/piece_{K}_of_{N}_arm{k}.jsonl")
R = [json.loads(l) for f in sorted(os.listdir(O)) if f.endswith(".jsonl") for l in open(f"{O}/{f}")]; assert R
for r in R: print("ROW", json.dumps(r), flush=True)
print("::result::", json.dumps({"rows": len(R), "minutes": round((time.time() - t) / 60, 1)}))
