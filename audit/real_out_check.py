"""Collected rows of the real TEST half against the branches, the list and the export.  usage: in results/real_test of synthesis 0543080b; R = the repository"""
import json,hashlib,subprocess as sp,collections,os
R="/home/user/eml_solomonoff_induction"; H=json.load(open("sha256.json")); git=lambda *a:sp.run(["git","-C",R,*a],capture_output=True,check=True).stdout
print(str(H)[:300]); J=[l.split() for l in open("../../notes/real_shards.tsv") if l.startswith("real_")]; assert len(J)==95
ex=json.loads(git("show","b37786a:data_real_test/real_sha256.json")); C=collections.Counter(); drv=collections.defaultdict(set); n=0; seen=set(); keys=set()
for b,k,j,h in J:
    f=f"real_{j}_{b}_{k[0]}.jsonl"; T=[x for x in os.listdir(".") if x==f or x.startswith(f[:-6]+"_own")]; assert f in T
    for x in T: assert open(x,"rb").read()==git("show",f"origin/{h}:results/{x}"),x; seen.add(x)
    for i in range(1,6):
        if f"real-{i}"!=h: assert not [x for x in git("ls-tree","-r","--name-only",f"origin/real-{i}","results").decode().split() if x==f"results/{f}"],(f,i)
    for l in open(f):
        r=json.loads(l); n+=1; q=(r["file"],r["seed"],r.get("arm") or r["method"]); assert q not in keys; keys.add(q); assert r["file"]==b+".npz" and r["seed"]//10==int(b[5:]); assert ex[b+".npz"]["file"][:16]==r["block"] and r["host"]==h and r.get("shard",k)==k; assert j=="tab" or abs(r["host_factor_after"]/r["host_factor"]-1)<=.2; ("ok"!=r["status"]) or [None for a in r["keys"] if a not in (f"{r['seed']}_X",f"{r['seed']}_y") and not (j=="tab" and a.endswith("_Z") and a[:-2]==str(r["seed"]))]==[] or 1/0
        C[j,q[2],r["status"][:40]]+=1; drv[j].add(str({k:v for k,v in r.items() if k in("driver","code","lib")})); n0=r
print(n,"rows; files not in list:",sorted(set(os.listdir("."))-seen)); [print(k,v) for k,v in sorted(C.items())]; [print(k,len(v),str(v)[:300]) for k,v in drv.items()]

assert n==2105 and len({k[:2] for k in keys})==105
for f,v in H.items(): assert hashlib.sha256(open(f,"rb").read()).hexdigest()==v,f
print("all checks passed")
