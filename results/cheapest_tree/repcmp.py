import json,statistics as S; from truth import err
R={(r["code"],r["seed"]):r for r in map(json.loads,open("touch.jsonl"))}; Q=[json.loads(l) for l in open("rep.jsonl")]; assert len(Q)==180
tot=dict(ours=0,mend=0); same=dict(ours=0,mend=0); W=[0,0,0]; D=[]
for s in sorted({q["seed"] for q in Q}):
    g={c:sorted((q for q in Q if (q["code"],q["seed"])==(c,s)),key=lambda q:(q["off"],q["rep"])) for c in ("ours","mend")}; row=[]
    for c in g:
        k=sum(q["trees"]==R[c,s]["trees"] for q in g[c] if q["off"]==0); same[c]+=k
        e=[err(q["show"],s)<.01 for q in g[c]] if g[c][0]["block"]=="laws" else []; tot[c]+=sum(e)
        row.append(f"{c} same-seed repeats equal {k}/2 lp-first "+" ".join("%+.2f"%(q["lp"]-R["ours",s]["lp"]) for q in g[c])+f" right {sum(e)}/{len(e)}")
    for a,b in zip(g["ours"],g["mend"]):
        assert (a["off"],a["rep"])==(b["off"],b["rep"]); d=b["lp"]-a["lp"]; D.append(d); W[(d>1e-3)-(d<-1e-3)]+=1
    print(s,"first dlp %+.2f"%(R["mend",s]["lp"]-R["ours",s]["lp"]),"\n   ",row[0],"\n   ",row[1])
print("same-seed repeats equal to the first run, of 36",same,"right (1%) of 85",tot,"pairs: equal,mend higher,mend lower",W,"mean dlp",S.mean(D),"median",S.median(D),"secs",[S.median(q["secs"] for q in Q if q["code"]==c) for c in same])
