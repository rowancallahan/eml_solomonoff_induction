# python rss.py CODE_DIR LIBCACHE seed -> peak RSS (MB) of one rand draw; LIBCACHE 0 = code as is
import sys, os, resource, runpy, functools
code, n, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.chdir(code); sys.path.insert(0, code); import graph_eml as G
if n: G._lib = functools.lru_cache(maxsize=n)(G._lib.__wrapped__)
sys.argv = ["rand_lite.py", "rand", seed]; import atexit; atexit.register(lambda: print("RSS", code.split("/")[-1], n, seed, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MB", file=sys.stderr))
runpy.run_path(os.path.dirname(os.path.abspath(__file__)) + "/rand_lite.py", run_name="__main__")
