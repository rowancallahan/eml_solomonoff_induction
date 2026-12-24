# One Fluid CPU job = part K/N of the driver, unchanged.   usage: python job.py main|vasst|dry K/N
import json, os, subprocess, sys, shutil
H = os.path.dirname(os.path.abspath(__file__)); W, S = sys.argv[1:]; O = f"/tmp/out_{W}_{S.replace('/', '_')}.jsonl"
if not shutil.which("ps"): subprocess.run("apt-get -qq update && apt-get -qq install -y procps", shell=True, check=True)
print("CPUS", os.cpu_count(), "MEM_GB", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1), sys.version.split()[0], flush=True)
subprocess.run([sys.executable, f"{H}/drv/diag/start_drive.py", "run", W, S, O], env=dict(os.environ, NL=f"{H}/nl", HOST="fluid-cpu"), check=True)
for l in open(O): print("ROW", l.strip(), flush=True)
print("::result::", json.dumps({"rows": sum(1 for _ in open(O))}))
