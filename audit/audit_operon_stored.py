# operon_pick on the stored fronts of grid-trig-operon (odd, autofe). usage: cd grid-linear checkout; python AUDIT/audit_operon_stored.py
import sys,os,json,subprocess,types; sys.path[:0]=[os.path.dirname(os.path.dirname(os.path.abspath(__file__))),os.getcwd()]; sys.modules["bench"]=types.SimpleNamespace(TARGETS={})
import operon_pick as K, bl_grid as G, collections
c=collections.Counter()
for s in ("odd","autofe"):
    for l in subprocess.run(["git","show",f"origin/grid-trig-operon:results/grid_operon_{s}.jsonl"],capture_output=True,text=True,check=True).stdout.splitlines():
        r=json.loads(l); X,y=G.data(s,r["case"],r["seed"])[:2]; k=K.pick(X,y,r["front"]); f=r["front"]; c[s,"n"]+=1; c[s,"bic"]+=r["exact"]; c[s,"front"]+=r["front_exact"]; c[s,"mdl_sd"]+=f[k["mdl"]]["exact"]; c[s,"length"]+=f[k["length"]]["exact"]
print(dict(c))
