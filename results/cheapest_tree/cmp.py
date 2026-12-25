import json,sys,collections as C,statistics as S
R={(r["code"],r["block"],r["seed"]):r for r in map(json.loads,open(sys.argv[1]))}
for b in ("near","laws","dev"):
    o={s:r for (c,k,s),r in R.items() if (c,k)==("ours",b)}; m={s:r for (c,k,s),r in R.items() if (c,k)==("mend",b)}
    P=[(o[s],m[s]) for s in sorted(m)]; ch=[(a,z) for a,z in P if (a["trees"],a["noise"])!=(z["trees"],z["noise"])]
    print(b,"sets",len(o),"level2",sum(r["level2"] for r in o.values()),"patched",len(P),"answer differs",len(ch),"lp moved >1e-6 with same trees",sum(abs(a["lp"]-z["lp"])>1e-6 for a,z in P)-sum(abs(a["lp"]-z["lp"])>1e-6 for a,z in ch),"median secs",[S.median(x[i]["secs"] for x in P) for i in (0,1)] if P else "")
    for a,z in ch: print(" ",a["seed"],"p",a["p"],"dlp %+.3f"%(z["lp"]-a["lp"]),a["noise"],z["noise"],"\n     ours",a["show"],"\n     mend",z["show"])
