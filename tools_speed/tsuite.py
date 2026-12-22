# python tsuite.py CODE_DIR SUITE [seeds, e.g. 0 or 1,2] -> the suite's rows plus "wall": seconds of the whole run (data + every noise fit), from outside the headline code
import sys, os, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1]); import bench_unified as B
t, emit = [time.time()], B.emit
def timed(row): emit(row | dict(wall=round(time.time() - t[0], 1))); t[0] = time.time()
B.emit = timed; getattr(B, sys.argv[2])(**(dict(seeds=tuple(map(int, sys.argv[3].split(",")))) if len(sys.argv) > 3 else {}))
