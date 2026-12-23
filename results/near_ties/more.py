import json,os,collections as C,numpy as np
S=os.environ["S"]; R={r["law"]:r for r in map(json.loads,open(S+"/near.jsonl"))}; E=json.load(open(S+"/near_graded.json")); O={e["law"]:e for e in json.load(open("/tmp/newlaw/wt/semi/results/semi/graded.json")) if e["arm"]=="normal"}
print("vs stored: gained",[e["law"] for e in E if e["right"] and not O[e["law"]]["right"]],"lost",[e["law"] for e in E if not e["right"] and O[e["law"]]["right"]])
W=[e for e in E if not e["right"]]; G=[e for e in E if e["right"]]; print("wrong, (missed,false)",C.Counter((e["missed"]>0,e["false"]>0) for e in W)); print("lines wrong",sorted(C.Counter(e["lines"] for e in W).items()),"right",sorted(C.Counter(e["lines"] for e in G).items()))
al=[(e,a) for e in E for n in R[e["law"]]["note"] for a in n["alt"]]; print("alts",len(al),"higher",[(e["law"],e["right"],round(a["nats"],2)) for e,a in al if a["nats"]<-.05]); print("lines by first kind",C.Counter((e["right"],n["alt"][0]["kind"]) for e in E for n in R[e["law"]]["note"]))
print("missed terms",sum(e["missed"] for e in W),"named",sum(len(e["named"]) for e in W),"of all lines in wrong laws",sum(e["lines"] for e in W))
for o in (3,5,10,20): f=lambda Q:sum(any(a["nats"]<np.log(o) for n in R[e["law"]]["note"] for a in n["alt"]) for e in Q); print("odds",o,"speaks wrong",f(W),len(W),"right",f(G),len(G))
print("named, by kind of the term",C.Counter(e["truth"][i][0] for e in W for i in e["named"]))
for e in W:
    if e["named"]: print(e["law"],e["table"],"K",e["K"],"named",[e["truth"][i][:2] for i in e["named"]],"|",R[e["law"]]["expr"][:160],"|"," ".join(R[e["law"]]["text"][:-1])[:600])
