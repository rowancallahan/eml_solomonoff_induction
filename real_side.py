"""family_side.py (frozen, 8e5e5b5c8d36ce95, imported unchanged): BMS and SISSO++ on the files of real_block.py marked side (p <= 50 after cleaning).  usage: SRC=checkout of synthesis; python real_side.py run TAG_qq.npz OUT.jsonl; a fit can read only the _X and _y of its own fold (real_block.watch; field keys)"""
import sys, os, json, family_side as Q, real_block as B
assert Q.sha(Q.__file__)[:16] == "8e5e5b5c8d36ce95"; Q.__file__ = Q.W.__file__ = os.path.abspath(__file__)
if __name__ == "__main__":
    c, *a = sys.argv[1:]; assert c in ("one", "run")
    if c == "one": B.watch(Q, a[1], a[2])
    else: p = os.path.abspath(a[0]); assert json.load(open(p.rsplit("_", 1)[0] + "_sha256.json"))[os.path.basename(p)]["side"], "more than 50 inputs"
    getattr(Q, c)(*a)
