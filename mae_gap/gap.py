import json, collections as C, numpy as np
R=[json.loads(l) for l in open("results/grid_mae.jsonl")]; SU=("random","fair_term","new_forms","wide","nguyen","odd")
ok=lambda r: r["suite"] in SU and r["method"]!="operon" and not (r["method"]=="pysr" and r["suite"] in ("wide","odd"))
P=C.defaultdict(dict)
for r in R:
    if ok(r): P[r["suite"],r["case"],r["seed"]][r["method"]]=r
def gaps(col):
    out=[]
    for k,d in P.items():
        v=d.get("v2")
        if not v or v["status"]!="ok": continue
        o=[(min(r[col],1),m) for m,r in d.items() if m!="v2" and r["status"]=="ok"]
        if not o: continue
        b,m=min(o); a=min(v[col],1)
        out.append((k,a,b,m,v["exact"]))
    return out
if __name__=="__main__":
    for col in ("in_","ex"):
        g=gaps(col); big=[x for x in g if x[1]>1.5*x[2] and x[1]>.01]
        print(col,"runs",len(g),"mean v2",np.mean([x[1] for x in g]).round(4),"mean best",np.mean([x[2] for x in g]).round(4),"clear",len(big),"gap share of clear",round(sum(x[1]-x[2] for x in big)/sum(max(x[1]-x[2],0) for x in g),3))
        print(C.Counter(x[0][0] for x in big), "exact",sum(x[4] for x in big), C.Counter(x[3] for x in big).most_common(8))
        for s in SU: q=[x for x in g if x[0][0]==s]; print("  ",s,len(q),"v2",np.mean([x[1] for x in q]).round(4),"best",np.mean([x[2] for x in q]).round(4),"gap from clear",round(sum(x[1]-x[2] for x in big if x[0][0]==s),3))
