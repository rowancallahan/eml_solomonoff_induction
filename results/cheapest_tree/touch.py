import os; os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
import sys,json,subprocess,numpy as np; GA="/tmp/newlaw/ga"; ME=os.path.abspath(__file__)
def sets(b):
    if b=="laws": return [t["seed"] for t in json.load(open(GA+"/data_new_laws/block_truths.json")) if not {"sin","cos"}&set(t["kinds"])]
    return json.load(open("dev_keep.json")) if b=="dev" else list(range(764048,764144))
def data(b,s):
    if b=="laws": z=np.load(GA+"/data_new_laws/block.npz"); return z[f"{s}_X"],z[f"{s}_y"]
    if b=="dev": sys.path[:0]=[GA+"/audit",GA]; import family; D=family.draw(s); return D["X"],D["y"]
    sys.path.append("/home/user/eml_solomonoff_induction"); import bench_final; D=bench_final.near(s); return D["X"],D["y"]
def one(code,b,s):
    X,y=data(b,s); [sys.modules.pop(k,None) for k in ("model","infer","bench_unified")]; sys.path.insert(0,"/tmp/newlaw/wt/"+code); import infer,bench_unified as U; assert infer.__file__.startswith("/tmp/newlaw/wt/"+code); L=[]; f0=infer._lib
    def lib(Xb,shape,vs,level,cap,t): L.append((level,len(vs))); return f0(Xb,shape,vs,level,cap,t)
    infer._lib=lib; r=U.fit(X,y,"normal",budget=170.,seed=s,max_gb=4)[1]; st=r["st"]; xs=" + ".join(infer.model.show(e,iter(th)) for e,th in r["st0"].items())
    return dict(seed=s,block=b,code=code,p=X.shape[1],secs=round(r["secs"],1),lp=r["st0"].lp,top=st.top,trees=repr(r["st0"].trees),show=xs,libs=L,level2=any(l==2 for l,_ in L),noise=r["noise"])
if sys.argv[1]=="one": print(json.dumps(one(sys.argv[2],sys.argv[3],int(sys.argv[4])),default=float)); sys.exit()
from multiprocessing.pool import ThreadPool
out=sys.argv[2]; J=[] if sys.argv[3]=="mended" else [(c,b,s) for a in sys.argv[3:] for c,b in [a.split(":")] for s in sets(b)]; done={(r["code"],r["block"],r["seed"]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
def go(j):
    p=subprocess.run([sys.executable,ME,"one",*map(str,j)],capture_output=True,text=True); assert p.returncode==0,(j,p.stderr[-1200:]); return json.loads(p.stdout.splitlines()[-1])
if sys.argv[3]=="mended": J=[("mend",r["block"],r["seed"]) for r in map(json.loads,open(out)) if r["code"]=="ours" and r["level2"]]
J=[j for j in J if j not in done]; print(len(J),"runs",flush=True)
with ThreadPool(int(os.environ["NP"])) as P, open(out,"a") as f:
    for r in P.imap_unordered(go,J): f.write(json.dumps(r)+"\n"); f.flush()
print("ALL")
