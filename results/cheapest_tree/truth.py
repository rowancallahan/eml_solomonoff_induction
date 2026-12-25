import json,sys,re,numpy as np
F=dict(mul=lambda a,b:a*b,div=lambda a,b:a/b,add=lambda a,b:a+b,sub=lambda a,b:a-b,inv=lambda a:1/a,sq=lambda a:a*a,square=lambda a:a*a,cube=lambda a:a**3,tanh=np.tanh,abs=np.abs,sqrt=np.sqrt,ln=np.log,log=np.log,exp=np.exp,cos=np.cos,sin=np.sin,eml=lambda a,b:np.exp(a)-np.log(b))
def terms(s):  # split on top-level " + "
    d,o,c=0,[],""
    for t in re.split(r"( \+ |[()])",s):
        d+=(t=="(")-(t==")")
        if t==" + " and d==0: o.append(c); c=""
        else: c+=t
    return o+[c]
Z=np.load("/tmp/newlaw/ga/data_new_laws/block.npz"); T={t["seed"]:t for t in json.load(open("/tmp/newlaw/ga/data_new_laws/block_truths.json"))}
def err(show,s):  # rms distance from the noiseless truth to the span of the terms, over the truth's sd left after a linear fit in X
    X=Z[f"{s}_X"]; E={**F,**{f"x{i+1}":X[:,i] for i in range(X.shape[1])}}; f=eval(T[s]["truth"],E); one=np.ones(len(X)); r=lambda B:(f-B@np.linalg.lstsq(B,f,rcond=None)[0]).std()
    return r(np.column_stack([one]+[eval(t,E)*one for t in terms(show)]))/r(np.column_stack([one,X]))
if __name__=="__main__":
    R={(r["code"],r["seed"]):r for r in map(json.loads,open("touch.jsonl")) if r["block"]=="laws"}
    S=sorted(s for c,s in R if c=="mend"); e={(c,s):err(R[c,s]["show"],s) for s in S for c in ("ours","mend")}
    for th in (.01,.03,.1): print(th,"right: ours",sum(e["ours",s]<th for s in S),"mend",sum(e["mend",s]<th for s in S),"lost",[s for s in S if e["ours",s]<th<=e["mend",s]],"gained",[s for s in S if e["mend",s]<th<=e["ours",s]],"of",len(S))
    for s in S:
        if R["ours",s]["trees"]!=R["mend",s]["trees"]: print(s,"%.4f %.4f"%(e["ours",s],e["mend",s]))
