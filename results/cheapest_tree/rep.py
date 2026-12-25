import sys,json,subprocess; from multiprocessing.pool import ThreadPool
src=open("touch.py").read(); assert src.count("budget=170.,seed=s")==1 and src.count("sys.argv[4])))")==0 and src.count("one(sys.argv[2],sys.argv[3],int(sys.argv[4]))")==1
open("touch_rep.py","w").write(src.replace("budget=170.,seed=s","budget=170.,seed=s+int(sys.argv[5])"))
R={(r["code"],r["block"],r["seed"]):r for r in map(json.loads,open("touch.jsonl"))}
D=[(b,s) for (c,b,s),r in R.items() if c=="mend" and r["trees"]!=R["ours",b,s]["trees"]]; assert len(D)==18
J=[(c,b,s,k,i) for i,k in enumerate((0,0,1,2,3)) for b,s in D for c in ("ours","mend")]; print(len(J),"runs",flush=True)
def go(j):
    p=subprocess.run(["/tmp/newlaw/py/bin/python","touch_rep.py","one",*map(str,j[:4])],capture_output=True,text=True); assert p.returncode==0,(j,p.stderr[-1200:]); return dict(json.loads(p.stdout.splitlines()[-1]),off=j[3],rep=j[4])
with ThreadPool(4) as P, open("rep.jsonl","w") as f:
    for r in P.imap_unordered(go,J): f.write(json.dumps(r)+"\n"); f.flush()
print("FINISHED")
