"""The added measured development sets (notes/real_more_rule.md, real_more_list.md): official OpenML files -> rows after the written cleaning. usage: python real_more_data.py build (once: hashes, sizes -> data/real_sets/more_clean.json) | fetch [k/n] (download and check against them) 
D: identifiers, other targets and columns computed from the target. G: the object that repeats; its column gives the folds and is not an input. Text and nominal columns with more than 20 levels, columns with > 20% missing and constant ones go by the general rule (real_sets.clean)."""
import sys, os, json, zlib, urllib.request, numpy as np, pandas as pd, real_sets as R
P, F = "data/real_sets/raw", "data/real_sets/more_clean.json"
D = {8: "selector", 192: "row_number", 315: "state,county,community,communityname,fold", 495: "pitchers_name", 525: "hitters_name", 538: "FICE,College_name", 544: "z", 1096: "University,average.salary", 1098: "STATE", 4544: "V118", 40916: "Country,Happiness Rank,Standard Error,Dystopia Residual", 41700: "runstatus,repetition", 41704: "runstatus,repetition",
     42125: "full_name,2016_gross_pay_received,2016_overtime_pay", 42130: "provider_name,provider_street_address,provider_zip_code,average_covered_charges,average_medicare_payments", 42207: "datetime,PM.sub.2.5..sub..particulate.matter..Hourly.measured.", 42208: "total_amount,lpep_pickup_datetime,lpep_dropoff_datetime,VendorID,RatecodeID,PULocationID,DOLocationID", 42332: "ksat_field,site_key,labsampnum,usiteid,confidence_degree,source_db",
     42351: "G1,G2", 42371: "Movie", 42571: "id", 43144: "Run2,Run3,Run4", 43250: "date", 43359: "Unnamed:_0,slug,updated,released", 43660: "Id", 43714: "Model", 43747: "ObjectID,CAS,Units,Units1,Name,Address,Zip,Date", 43785: "Book_Id,book_Title,Author_Name", 44974: "umem", 45081: "tree_id,reference_id", 46586: "CAS,SMILES,Set", 46669: "Address,Summary,Zip", 46772: "rentsqm,district",
     47247: "postcode,date", 47287: "rdc_label,median_cell_usd,p25_usd,p75_usd", 48209: "price_local,price_eur,source_url,checked,evidence,null_reason", 48264: "district_code,district,literacy_rate_male_pct,literacy_rate_female_pct", 48321: "model,model_number,tracked_low_usd"}
G = {482: "group", 555: "Subject", 41700: "instance_id", 41704: "instance_id", 41980: "row_id", 42130: "provider_id", 42207: "Site.Name", 42332: "location_id", 43250: "team", 43747: "Sample_ID", 43927: "region", 44974: "id", 44992: "GameName", 45081: "latitude,longitude", 47287: "cdt_code", 48209: "perfume"}
T = {42371: "Gross", 4544: "V117"}  # the target the source documents, where OpenML's default is another column
OUT = {44027: "file of 378 MB, limit 200", 44966: "target has 8 values", 46674: "target has 2 values", 46612: "the study's target is death; platelets is the converter's choice"}  # known from the files' columns, before any fit
MORE = {e["name"]: e for e in json.load(open(F))} if os.path.exists(F) else {}
TAB = lambda n, p: 3 + 3e-3 * n * p  # raw seconds of one TabPFN fold
def path(e): return f"{P}/openml_{e['id']}." + e["url"].rsplit(".", 1)[1]
def get(e):
    os.makedirs(P, exist_ok=True); p = path(e)
    if not os.path.exists(p): urllib.request.urlretrieve(e["url"], p + ".part"); os.replace(p + ".part", p)
    b = open(p, "rb").read(); assert len(b) < 2e8 and e.get("sha256", R.sha(b)) == R.sha(b), e["name"]; return b
def frame(e):  # -> y, X, group of every row, cleaned and cut to 1,500 rows
    b = get(e); d = R.arff(b) if e["url"].endswith("arff") else pd.read_parquet(path(e)); g = G.get(e["id"]); k = None
    if g: k = d[g.split(",")].astype(str).agg("|".join, axis=1); k = pd.Series([v[:-len(str(a)) - 1] for v, a in zip(k, d["algorithm"])], index=d.index) if g == "row_id" else k  # row_id = instance-algorithm
    drop = [c for c in D.get(e["id"], "").split(",") if c] + (g.split(",") if g and e["id"] != 45081 else []); assert set(drop) <= set(d.columns) and e["target"] in d, (e["name"], set(drop) - set(d.columns)); y, X, lost = R.clean(d, e["target"], drop)
    i = np.random.default_rng(0).permutation(len(y))[:1500]; full = len(y); X, y, k = X.iloc[i], y[i], None if k is None else k.loc[X.index].values[i]; V = np.ascontiguousarray(X.values); return y, np.ascontiguousarray(V[:, V.std(0) > 0]), k, lost, full
def load(n):  # the cleaned matrices are kept in P/NAME.npz; every load checks their hashes
    e = MORE[n]; f = f"{P}/clean_{e['id']}.npz"
    if not os.path.exists(f): y, X, k, _, _ = frame(e); np.savez(f, X=X, y=y, k=np.array([] if k is None else k, str))
    z = np.load(f); X, y, k = z["X"], z["y"], z["k"] if e["objects"] else None; assert (len(y), X.shape[1], R.sha(X.tobytes()), R.sha(y.tobytes())) == (e["n"], e["p"], e["X"], e["y"]), n; return X, y, k
def folds(n, k, N):  # no group: the auditor's rule; groups: in random order, each to the smallest fold so far
    r = np.random.default_rng([zlib.crc32(n.encode()), 5])
    if k is None: return r.permutation(N) % 5
    f, c, u = np.empty(N, int), np.zeros(5, int), np.unique(k)
    for v in u[r.permutation(len(u))]: j = int(np.argmin(c)); f[k == v] = j; c[j] += (k == v).sum()
    return f
def build():
    A, bad = [], []
    for e in json.load(open("data/real_sets/more.json")):
        if e["id"] in OUT: bad.append((e["name"], OUT[e["id"]])); continue
        e["target"] = T.get(e["id"], e["target"]); e.pop("drop"); e["sha256"] = R.sha(get(e)); y, X, k, lost, full = frame(e); N, p = X.shape; v = len(np.unique(y)); g = 0 if k is None else len(np.unique(k)); c = np.bincount(folds(e["name"], k, N), minlength=5) if N >= 40 else [0]
        why = "N < 40" if full < 40 else "p < 2" if p < 2 else f"target has {v} values" if v < 10 else "p > 20,000" if p > 20000 else "fewer than 5 objects or a fold of < 5 rows" if k is not None and g < 5 or min(c) < 5 else ""
        if why: bad.append((e["name"], why)); continue
        A.append(e | dict(N=full, n=N, p=p, X=R.sha(X.tobytes()), y=R.sha(y.tobytes()), objects=g, group=G.get(e["id"], ""), dropped=D.get(e["id"], ""), dropped_text=[str(q) for q in lost], y_values=v))
    json.dump(A, open(F, "w"), indent=0); print(len(A), "sets;", sum(e["p"] >= e["n"] / 5 for e in A), "wide,", sum(e["objects"] > 0 for e in A), "with folds by object"); print("| set | rows (used) | p | target | objects | left out by the cleaning |\n|---|---|---|---|---|---|"); [print(f"| {e['name']} | {e['N']} ({e['n']}) | {e['p']} | {e['target'][:45]} | {e['objects'] or ''} {e['group']} | {', '.join(e['dropped_text'])[:110]} |") for e in A]; print("\nLeft out: " + "; ".join(f"{n}: {w}" for n, w in bad))
def share(k):  # k/n = the k-th of n hosts: whole sets, dearest first, each to the host with the least so far. Cost = 3 timed fits of 180 raw s + TabPFN's time (fitted to its stored rows)
    a, b = map(int, k.split("/")); c = np.zeros(b); H = [[] for _ in c]; cost = lambda e: 540 + TAB(e["n"], e["p"])
    for e in sorted(MORE.values(), key=lambda e: (-cost(e), e["name"])): j = int(np.argmin(c)); c[j] += cost(e); H[j].append(e["name"])
    assert sum(map(len, H)) == len(MORE); return H[a]
def fetch(k="0/1"): N = share(k); [load(n) for n in N]; print(len(N), "sets loaded, all hashes right")
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
