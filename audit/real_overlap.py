"""Same data under another name? Compares the value sets of all numeric columns (>= 20 distinct values) of the new real sets with the TEST half; prints pairs of names and counts only, no values. Agreement by chance: the same column shifted.  Run in a directory with the raw files: t/ and r/ (TEST), cd/ (candidates), cj.txt (id url name)."""
import sys; sys.path.append("py")
import glob,csv,json,zlib,struct,numpy as np,rdata,multiprocessing as mp,os
def cols_arff(p):
    n=[];H=[];d=False;rows=[]
    for l in open(p,encoding="utf-8",errors="replace"):
        s=l.strip()
        if not s or s[0]=="%": continue
        if not d:
            if s.lower().startswith("@attribute"): H.append(s)
            d=s.lower().startswith("@data"); continue
        if len(rows)<60000: rows.append(s)
    if rows[0][0]=="{":
        C=[{} for _ in H]
        for i,s in enumerate(rows):
            for t in s.strip("{}").split(","):
                q=t.split(None,1)
                if len(q)==2 and q[0].isdigit(): C[int(q[0])][i]=q[1]
        raw=[list(c.values()) for c in C]
    else:
        R=[r for r in csv.reader((s.replace("\\'","").replace('\\"',"") for s in rows),quotechar="\"" if sum(s.count('"') for s in rows)>sum(s.count("'") for s in rows) else "'",skipinitialspace=True)]; m=len(H); R=[r for r in R if len(r)==m]; print("parsed only",p,len(R),"of",len(rows)) if len(R)<.9*len(rows) else None; raw=list(zip(*R))
    return [num(c) for c in raw]
def isn(v):
    v=v.strip("'\" ")
    if v in("?",""): return None
    try: return float(v)
    except ValueError: return False
def num(c):
    v=[isn(str(x)) for x in c]; return None if any(x is False for x in v) else np.array([x for x in v if x is not None],float)
def leaves(o):
    if hasattr(o,"columns"):
        for c in o.columns:
            a=np.asarray(o[c]); 
            if a.dtype.kind in "fiu": yield a.astype(float)
    elif isinstance(o,dict): 
        for v in o.values(): yield from leaves(v)
    elif isinstance(o,(list,tuple)):
        for v in o: yield from leaves(v)
    elif hasattr(o,"dtype") and o.dtype.kind in "fiu": a=np.asarray(o,float); yield from (a.T if a.ndim==2 else [a.ravel()])
def fp(c): u=np.unique(np.round(c[np.isfinite(c)],6)); return u if len(u)>=20 else None
def unz(b): import bz2,lzma; return {b"2":lambda:bz2.decompress(b[5:]),b"Z":lambda:lzma.decompress(b[5:],lzma.FORMAT_RAW,filters=[dict(id=lzma.FILTER_LZMA2,preset=6)])}.get(b[4:5],lambda:zlib.decompress(b[4:]))()
def lazy(stem,name):
    x=rdata.conversion.convert(rdata.parser.parse_data(zlib.decompress(open(stem+".rdx","rb").read(),47) )); off,ln=[int(v) for v in x["variables"][name]]; b=open(stem+".rdb","rb").read()[off:off+ln]; return rdata.conversion.convert(rdata.parser.parse_data(unz(b)))
def load(a):
    k,p=a
    if k=="arff": return p,[u for c in cols_arff(p) if c is not None and (u:=fp(c)) is not None]
    o=lazy(*p) if k=="lazy" else rdata.read_rda(p); return str(p),[u for c in leaves(o) if (u:=fp(np.asarray(c,float))) is not None]
if __name__=="__main__":
    J=[("arff",p) for p in glob.glob("t/*.arff")]+[("rda",glob.glob(f"r/*/**/{n}",recursive=True)[0]) for n in ("NIR.rda","nir.rda","degelder.rda","yeast.RData")]+[("lazy",("r/x_r-bms-0.3.5-r41hc72bb7e_1/lib/R/library/BMS/data/Rdata","datafls")),("lazy",("r/x_r-cardata-3.0_5-r41hc72bb7e_1/lib/R/library/carData/data/Rdata","Salaries"))]
    K=[("arff",p) for p in glob.glob("cd/*.arff")]; N={l.split()[0]:l.split()[2] for l in open("cj.txt")}
    with mp.Pool(4) as P: R=P.map(load,sorted(J+K,key=lambda a:-os.path.getsize(a[1]) if a[0]!="lazy" else 0),chunksize=1)
    T={p:c for p,c in R if not p.startswith("cd/")}; C={p:c for p,c in R if p.startswith("cd/")}; print(len(T),"test",len(C),"candidates; without usable columns:",[p for p,c in R if not c]); H=0
    # shared: >= 90% of the distinct values of the smaller column occur in the other; "strong" = values that are not small integers
    for t,a in T.items():
        for c,b in C.items():
            s=[]
            for u in a[:400]:
                for v in b[:400]:
                    m,g=(u,v) if len(u)<=len(v) else (v,u)
                    r=len(np.intersect1d(m,g))/len(np.union1d(m,g))
                    if r<.3: continue
                    w=np.diff(m).min(); k=max(np.isin(np.round(m+z*w,6),g).mean() for z in (1,2,3,5,7))  # shifted copy = agreement by chance
                    if k<.5*r: s.append((round(float(r),2),round(float(k),2),len(m)))
            if s: H+=1; print(t.split("/")[-1][:24],"~",N[c[3:-5]],"| pairs",len(s),"best (share, by chance, values)",sorted(s)[-3:])
    print("pairs flagged",H)
