import json,sys,collections as C,numpy as np
E=json.load(open(sys.argv[1])); T=sorted({e["table"] for e in E}); by={t:[e for e in E if e["table"]==t] for t in T}; rng=np.random.default_rng(0); O=[]
for _ in range(10000): Q=[e for i in rng.integers(len(T),size=len(T)) for e in by[T[i]]]; O.append([np.mean([e["lines"]>0 for e in Q if e["right"]==r]) for r in (False,True)])
print(len(T),"tables; 80%% over tables: wrong %.3f to %.3f, right %.3f to %.3f"%tuple(np.percentile(np.array(O),[10,90],axis=0).T.ravel())); print("lines",sorted(C.Counter((e["right"],e["lines"]) for e in E).items()),"copies only, right",sum(0<e["lines"]==e["copies"] for e in E if e["right"]),"wrong",sum(0<e["lines"]==e["copies"] for e in E if not e["right"]))
print("speaking right laws by table",C.Counter(e["table"] for e in E if e["right"] and e["lines"])); print("wrong (missed,false)",C.Counter((e["missed"]>0,e["false"]>0) for e in E if not e["right"]))
