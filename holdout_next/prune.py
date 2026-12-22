import json,glob,sys,re
from collections import Counter
from forms import F
S=sys.argv[1]; rd=lambda p:[r for f in sorted(glob.glob(p)) for r in map(json.loads,open(f)) if r[0]!="done" and r[2]<1e-5]
bad={r[0] for r in rd(S+"/ref_*.jsonl")}; E={frozenset(r[:2]) for r in rd(S+"/own_*.jsonl")}; keep=set(F)-bad
while True:
    c=Counter(n for e in E if e<=keep for n in e)
    if not c: break
    keep.remove(max(c,key=lambda n:(c[n]-1.5*(F[n][3]=="L"),n)))
print(len(bad),len(keep),Counter((F[n][3],F[n][4]) for n in keep)); print("dropped L",[n for n in F if F[n][3]=="L" and n not in keep]); json.dump(sorted(keep),open(S+"/keep.json","w"))
