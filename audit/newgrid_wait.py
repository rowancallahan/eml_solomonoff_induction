"""Waits until results/grid_TAG_all_0..6.jsonl on search-additive are complete; counts lines only, reads no result.  1321 = 989 rows of the eleven suites of grid_combined + SRBench 108 + core_poly 108 + breadth 96 + p = 1000 20."""
import sys, time, subprocess
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout
FILES = [f"results/grid_{sys.argv[1]}_all_{k}.jsonl" for k in range(7)]; last = None
while True:
    git("fetch", "-q", "origin", "search-additive"); have = set(git("ls-tree", "--name-only", "FETCH_HEAD", "results/").split()); n = [git("show", f"FETCH_HEAD:{f}").count("\n") if f in have else 0 for f in FILES]
    if n != last: print(time.strftime("%H:%M"), n, sum(n), flush=True); last = n
    if sum(n) >= 1321 and min(n) > 0: break
    time.sleep(120)
