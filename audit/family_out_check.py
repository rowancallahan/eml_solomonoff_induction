import sys,json,glob,hashlib,importlib,numpy as np
O,tag,first,n,mod=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; H=json.load(open(f"{O}/{tag}_sha256.json")); seen=[]; F=importlib.import_module(mod)
for q,p in enumerate(sorted(glob.glob(f"{O}/{tag}_??.npz"))):
    assert hashlib.sha256(open(p,"rb").read()).hexdigest()==H[p.split("/")[-1]]["file"]; Z=np.load(p); k=sorted(Z.files); S=sorted({int(a.split("_")[0]) for a in k}); assert k==sorted(f"{s}_{c}" for s in S for c in "Xy"); seen+=S
    for s in S: X,y=Z[f"{s}_X"],Z[f"{s}_y"]; assert X.ndim==2 and y.shape==(len(X),) and np.isfinite(X).all() and np.isfinite(y).all() and y.std()>0 and 50<=len(y)<=500 and 5<=X.shape[1]<=1000,s
    for s in S[::7]: D=F.draw(s); assert (D["X"]==Z[f"{s}_X"]).all() and (D["y"]==Z[f"{s}_y"]).all()
assert seen==list(range(first,first+n)) and len(H)==q+1; print(tag,q+1,"files,",n,"sets: complete, only X and y, finite, a second draw is identical")
