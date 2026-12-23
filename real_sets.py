"""The pool of eligible real sets and the pick by notes/real_sets_rule.md. usage: python real_sets.py pick | get -> data/real_sets/list.json (source, version, sha256, N, p; nothing about y but its number of distinct values)
OpenML files are read as text (ARFF); R objects come from conda packages, exported by real_sets.R to CSV with y first. Files live in data/real_sets/raw (not committed)."""
import sys, os, re, io, json, hashlib, subprocess, urllib.request, collections, numpy as np, pandas as pd
D = "data/real_sets"; sha = lambda b: hashlib.sha256(b).hexdigest(); order = lambda e: sha(f"{e['src']}:{e['name']}".encode())
# stratum | field | source | name | OpenML id or R package | target or R key | columns to drop (identifiers, other targets, computed from the target) | collection. Strata here are by the published size; `get` checks them after cleaning
POOL = """
wide|chem|openml|triazines|206|activity||
wide|chem|openml|pyrim|217|activity||
wide|chem|openml|pdgfr|409|oz322||oz
wide|chem|openml|pah|424|oz113||oz
wide|chem|openml|mtp2|430|oz1143||oz
wide|spec|openml|tecator|505|fat|moisture,protein|
wide|econ|openml|analcatdata_election2000|527|Gore00|County|analcat
wide|med|openml|pollution|542|MORT||
wide|eng|openml|auto93|569|class||
wide|other|openml|cocomo_numeric|1051|ACT_EFFORT||promise
wide|other|openml|nasa_numeric|1076|act_effort|recordnumber|promise
wide|other|openml|kc1-numeric|1070|NUMDEFECTS||promise
wide|econ|openml|USCrime|1089|R||dasl
wide|env|openml|MercuryinBass|1090|3_yr_Standard_Mercury|ID,Avg_Mercury,min,max|dasl
wide|econ|openml|residential_building|42366|Output_V.9|Output_V.10|
wide|econ|openml|Santander_transaction_value|42572|target|ID|
wide|gen|openml|riboflavin|46983|x||
wide|gen|openml|Acute_Myeloid_Leukemia|46134|MYC||
wide|gen|openml|Cancer_Drug_Response_expression|46138|Methotrexate_GDSC_1008||
wide|eng|openml|autoHorse|42224|price||
wide|spec|R|NIR|chemometrics|glucose||
wide|chem|R|PAC|chemometrics|y||
wide|spec|R|gasoline|pls|octane||
wide|spec|R|cellulose|ropls|viscosity||
wide|med|R|sacurine|ropls|age||
wide|spec|R|nir|kohonen|ethanol||
wide|eng|R|degelder|kohonen|cell.vol||
wide|gen|R|liver.toxicity|mixOmics|BUN||
wide|gen|R|nutrimouse|mixOmics|C14.0||
wide|gen|R|multidrug|mixOmics|first complete compound||
wide|gen|R|mice|spls|first||
wide|gen|R|eyedata|flare|TRIM32||
wide|agri|R|wheat|BGLR|yield, environment 1||
wide|agri|R|mice_bmi|BGLR|Obesity.BMI||
wide|econ|R|datafls|BMS|growth||
wide|gen|R|multitrait|qtl|first metabolite||
wide|med|R|listeria|qtl|survival time||
wide|med|R|hyper|qtl|blood pressure||
wide|chem|R|BloodBrain|caret|logBBB||
wide|chem|R|cox2|caret|log IC50||
wide|chem|openml|QSAR-TID-101188|3908|MEDIAN_PXC50|molecule_id|tid
wide|chem|openml|QSAR-TID-8|3604|MEDIAN_PXC50|molecule_id|tid
wide|chem|openml|QSAR-TID-10811|3843|MEDIAN_PXC50|molecule_id|tid
wide|chem|openml|QSAR-TID-100613|3751|MEDIAN_PXC50|molecule_id|tid
wide|chem|openml|QSAR-TID-101300|3415|MEDIAN_PXC50|molecule_id|tid
wide|chem|openml|QSAR-TID-12831|3748|MEDIAN_PXC50|molecule_id|tid
wide|chem|openml|QSAR-TID-101349|3599|MEDIAN_PXC50|molecule_id|tid
wide|chem|openml|QSAR-TID-11280|3864|MEDIAN_PXC50|molecule_id|tid
wide|env|openml|LimeSoda_RP.62_dataset|47090|SOC_target|SOC_target,SOM_target,pH_target,Clay_target|lime
wide|env|openml|LimeSoda_W.50_dataset|47100|SOC_target|SOC_target,SOM_target,pH_target,Clay_target|lime
wide|env|openml|LimeSoda_SL.125_dataset|47094|SOM_target|SOC_target,SOM_target,pH_target,Clay_target|lime
wide|env|openml|LimeSoda_SP.231_dataset|47096|SOM_target|SOC_target,SOM_target,pH_target,Clay_target|lime
wide|env|openml|LimeSoda_MG.44_dataset|47081|SOC_target|SOC_target,SOM_target,pH_target,Clay_target|lime
wide|env|openml|LimeSoda_SA.112_dataset|47091|SOC_target|SOC_target,SOM_target,pH_target,Clay_target|lime
mid|chem|openml|mtp|405|oz203||oz
mid|chem|openml|yprop_4_1|416|oz252||oz
mid|chem|openml|topo_2_1|422|oz267||oz
mid|chem|openml|benzo32|434|oz33||oz
mid|chem|openml|QSAR_Bioconcentration|46586|logBCF|CAS,SMILES,Set,Class|
mid|med|openml|bodyfat|560|class|Density|
mid|med|openml|plasma_retinol|511|RETPLASMA|BETAPLASMA|
mid|med|openml|cholesterol|204|chol||
mid|med|openml|infrared_thermography|46613|aveOralF|aveOralM,SubjectID|
mid|env|openml|kdd_coil_2|568|algae_2||
mid|econ|openml|us_crime|315|ViolentCrimesPerPop|state,county,community,communityname,fold|
mid|econ|openml|boston|531|MEDV||
mid|econ|openml|cps_85_wages|534|WAGE||
mid|econ|openml|colleges_usnews|538|Graduation_rate|FICE,College_name|
mid|econ|openml|OnlineNewsPopularity|4545|shares|url,timedelta|
mid|econ|openml|student_por|42351|G3|G1,G2|
mid|econ|openml|ames_housing|43926|Sale_Price||
mid|econ|openml|kings_county|44989|price||
mid|econ|openml|lisbon-house-prices|43660|Price|Id|
mid|econ|openml|CSM|42371|Gross|Movie|
mid|other|openml|baseball-hitter|525|1987_annual_salary_on_opening_day_in_thousands_of_dollars|hitters_name|
mid|other|openml|Moneyball|41021|RS|Team|
mid|other|openml|GeographicalOriginalofMusic|4544|V117|V118|
mid|other|openml|analcatdata_olympic2000|530|Total2000|Country,Gold2000,Silver2000,Bronze2000,Log1996,Log.population,Log.GDP,Log.athletes|analcat
mid|eng|openml|autoPrice|207|class||
mid|eng|openml|Crash|1092|Head_IC||dasl
mid|eng|openml|superconductivity|44964|critical_temp||
mid|eng|openml|Mercedes_Benz_Greener_Manufacturing|42570|y|ID|
mid|eng|openml|cars|44994|Price||
mid|agri|openml|wheat_quality|46621|Stability||
mid|agri|openml|sensory|546|Score||
mid|med|openml|ct_slices|46300|reference|patientId|
mid|gen|R|yeast|spls|first||
mid|eng|R|ash|chemometrics|SOT||
mid|econ|R|College|ISLR|Grad.Rate||
mid|econ|R|CASchools|AER|read||
mid|econ|R|HousePrices|AER|price||
mid|med|R|glyhb|faraway|glyhb||
mid|agri|R|kanga|faraway|basilar.length||
small|med|openml|sleep|205|total_sleep|body_weight_id|
small|med|openml|lowbwt|203|class||
small|med|openml|liver-disorders|8|drinks|selector|
small|med|openml|newton_hema|492|cells_percentage|id|
small|econ|openml|socmob|541|counts_for_sons_current_occupation||
small|econ|openml|strikes|549|strike_volume||
small|econ|openml|mu284|540|RMT85||
small|econ|openml|cps88wages|44984|wage||
small|econ|openml|health_insurance|44993|whrswk||
small|econ|openml|munich-rent-index-1999|46772|rent|rentsqm|
small|econ|openml|fiat-500|43828|price|ID|
small|econ|openml|diamonds|42225|price||
small|econ|openml|places|509|Economics|Place|
small|eng|openml|machine_cpu|230|class||
small|eng|openml|slump|41490|Compressive_Strength_Mpa|SLUMP_cm,FLOW_cm|
small|eng|openml|auction_verification|44958|verification.time|verification.result|
small|agri|openml|fishcatch|232|class||
small|agri|openml|treepipit|40505|counts||
small|chem|openml|QSAR_aquatic_toxicity|46295|8||
small|chem|openml|visualizing_ethanol|711|NOx||
small|env|openml|quake|209|richter||
small|env|openml|cloud|210|TE||
small|env|openml|visualizing_soil|688|resistivity||
small|other|openml|baskball|214|points_per_minute||
small|other|openml|visualizing_galaxy|690|velocity||
small|econ|R|Salaries|carData|salary||
small|econ|R|SLID|carData|wages||
small|econ|R|Leinhardt|carData|infant||
small|econ|R|Ornstein|carData|interlocks||
small|env|R|ozone|faraway|O3||
small|env|R|gala|faraway|Species||
"""
F = "stratum field src name id target drop coll".split(); pool = [dict(zip(F, l.split("|"))) for l in POOL.strip().splitlines()]; assert all(len(l.split("|")) == 8 for l in POOL.strip().splitlines())
# QSAR-TID and LimeSoda are collections of 868 and 18 wide sets: the first 8 and 6 by the same hash order stand in the pool
SAME = [{"autoHorse", "autoPrice"}, {"colleges_usnews", "College"}, {"cocomo_numeric", "nasa_numeric"}]  # versions of one set: only the first in the order can enter
SPLIT = [{k for v in json.load(open("data/real_split.json"))[h].values() for k in v} for h in ("development", "TEST")]  # drawn by the auditor, notes/real_sets_rule.md
EXTRA = json.load(open(f"{D}/extra.json")); SPLIT[0] |= {e["name"] for e in EXTRA}; assert not SPLIT[0] & SPLIT[1]  # wide and sparse, added later: development only (real_sets_extra.R)
CAP = dict(wide=25, mid=15, small=15)
def arff(b):  # dense or sparse ARFF text -> data frame of strings
    h, body = re.split(r"(?im)^\s*@data[^\n]*\n", b.decode("utf8", "replace"), maxsplit=1); cols = [(m[1] or m[2] or m[3]) for m in re.finditer(r"(?im)^\s*@attribute\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))", h)]
    L = [l for l in body.splitlines() if l.strip() and l.strip()[0] != "%"]
    if L[0].strip()[0] != "{": q = "'" if body.count("'") >= body.count('"') else '"'; return pd.read_csv(io.StringIO("\n".join(L)), names=cols, na_values=["?", " ?"], quotechar=q, skipinitialspace=True, escapechar="\\", low_memory=False)
    A = np.zeros((len(L), len(cols))); text = set()  # a column with text is an identifier: left out
    for i, l in enumerate(L):
        for t in filter(None, l.strip().strip("{}").split(",")):
            j, v = t.split()
            if re.fullmatch(r"[-+0-9.eE]+", v): A[i, int(j)] = float(v)
            else: text.add(int(j))
    assert len(text) <= 1; return pd.DataFrame(A, columns=cols).drop(columns=[cols[j] for j in text])
def clean(d, target, drop):  # -> y, X: the rule's cleaning
    y = pd.to_numeric(d[target]); X = d.drop(columns=[target] + [c for c in drop if c in d]); X = X.loc[:, X.isna().mean() <= .2]; k = X.notna().all(axis=1) & y.notna(); X, y = X[k], y[k]
    num = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]; nom = [c for c in X if c not in num and X[c].nunique() <= 20]; lost = [c for c in X if c not in num + nom]
    X = pd.concat([X[num]] + [pd.get_dummies(X[c].astype(str), prefix=c, drop_first=True) for c in nom], axis=1)
    X = X.astype(float); X = X.loc[:, X.std() > 0]; assert np.isfinite(X.values).all() and np.isfinite(y).all(); return y.values.astype(float), X, lost
def curl(u): return urllib.request.urlopen(u, timeout=60).read()
def raw(e):
    assert e["name"] in SPLIT[0] or e["name"] in SPLIT[1] and os.environ.get("FROZEN"), (e["name"], "sealed (TEST) until a version is frozen, or not in the list")
    os.makedirs(f"{D}/raw", exist_ok=True); p = f"{D}/raw/{e['src']}_{re.sub(r'[^A-Za-z0-9_.-]', '_', e['name'])}." + ("arff" if e["src"] == "openml" else "csv")
    if e["src"] == "openml":
        if not os.path.exists(p + ".json"): b = curl(f"https://www.openml.org/api/v1/json/data/{e['id']}"); open(p + ".json", "wb").write(b)
        m = json.load(open(p + ".json"))["data_set_description"]
        U = f"https://www.openml.org/data/v1/download/{m['file_id']}"  # the host allowed here
        if not os.path.exists(p): b = curl(U); open(p, "wb").write(b)
        b = open(p, "rb").read(); assert hashlib.md5(b).hexdigest() == m["md5_checksum"] and len(b) < 2e8; return arff(b), dict(url=U, version=m["version"], licence=m.get("licence"), sha256=sha(b))
    b = open(p, "rb").read(); P = json.load(open(f"{D}/r_packages.json"))[e["id"]]; return pd.read_csv(io.BytesIO(b)), dict(url=P["url"], version=P["version"], licence=P["licence"], sha256=P["sha256"], csv_sha256=sha(b))
def info(e):
    d, m = raw(e); t = d.columns[0] if e["src"] == "R" else e["target"]; y, X, lost = clean(d, t, e["drop"].split(",")); N, p = X.shape
    return e | m | dict(N=N, p=p, y_values=int(len(np.unique(y))), dropped_text=lost, true_stratum="wide" if p >= N / 5 else "mid" if p >= 10 else "small", eligible=bool(N >= 40 and 2 <= p <= 20000 and len(np.unique(y)) >= 10))
def r_packages(prefix):  # url, version, licence and sha256 of the conda builds the CSVs came from
    M = [json.load(open(f"{prefix}/conda-meta/{f}")) for f in os.listdir(f"{prefix}/conda-meta") if f.endswith(".json")]; ids = {e["id"] for e in pool if e["src"] == "R"}
    P = {i: next(dict(url=U, version=m["version"], licence=m.get("license"), sha256=m["sha256"]) for m in M if m["name"].lower() in (f"r-{i}".lower(), f"bioconductor-{i}".lower())) for i in sorted(ids)}; json.dump(P, open(f"{D}/r_packages.json", "w"), indent=1)
def one(i): print("ROW " + json.dumps(info(pool[int(i)])), flush=True)
def get():  # facts of every pool member -> data/real_sets/pool.json
    from multiprocessing.pool import ThreadPool; f = f"{D}/pool.json"; R = json.load(open(f)) if os.path.exists(f) else {}
    def go(i): p = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "one", str(i)], capture_output=True, text=True); return i, json.loads(p.stdout.split("ROW ")[1]) if p.returncode == 0 else p.stderr[-300:]
    with ThreadPool(3) as P:
        for i, r in P.imap_unordered(go, [i for i, e in enumerate(pool) if e["name"] not in R]):
            if isinstance(r, str): print(pool[i]["name"], "FAILED", r.replace("\n", " ")); continue
            R[r["name"]] = r
    json.dump(R, open(f, "w"), indent=1); print(len(R), "of", len(pool))
def pick():  # the pick before the 15 removals; list.json now holds the 40 that remain, so this must not be run again
    assert not os.path.exists(f"{D}/list.json"); R = json.load(open(f"{D}/pool.json")); assert len(R) == len(pool); out, n = [], collections.Counter()
    for e in sorted(R.values(), key=order):
        s = e["true_stratum"]; pk = e["coll"] or (e["id"] if e["src"] == "R" else e["name"]); k = [(s,), (s, e["field"]), ("coll", pk)]
        if not e["eligible"] or n[k[0]] >= CAP[s] or n[k[1]] >= 5 or n[k[2]] >= (4 if e["src"] == "R" else 3) or any({e["name"], o["name"]} <= g for g in SAME for o in out): continue
        out.append(e); n.update(k)
    out.sort(key=lambda e: (["wide", "mid", "small"].index(e["true_stratum"]), e["field"], e["name"])); json.dump(out, open(f"{D}/list.json", "w"), indent=1)
    print(f"| set | field | source | N | p | target |\n|---|---|---|---|---|---|"); [print(f"| {e['name']} | {e['true_stratum']}, {e['field']} | {e['src']} {e['id']} | {e['N']} | {e['p']} | {e['target']} |") for e in out]; print(len(out), collections.Counter(e["true_stratum"] for e in out), "not eligible:", [e["name"] for e in R.values() if not e["eligible"]])
def load(n):  # -> X, y of a listed set after cleaning and the 1,500-row cap; the row order is fixed and its hash checked
    e = next(e for e in json.load(open(f"{D}/list.json")) + EXTRA if e["name"] == n); d, m = raw(e); assert m["sha256"] == e["sha256"] and m.get("csv_sha256") == e.get("csv_sha256"); y, X, _ = clean(d, d.columns[0] if e["src"] == "R" else e["target"], e["drop"].split(","))
    X = X.values; assert X.shape == (e["N"], e["p"]); i = np.random.default_rng(0).permutation(len(y))[:1500]; X, y = np.ascontiguousarray(X[i]), y[i]; X = np.ascontiguousarray(X[:, X.std(0) > 0]); h = dict(n=len(y), p=X.shape[1], X=sha(X.tobytes()), y=sha(y.tobytes())); H = json.load(open(f"{D}/clean_hashes.json")) if os.path.exists(f"{D}/clean_hashes.json") else {}; assert H.get(n, h) == h, n; return X, y, h
def hashes(): H = {n: load(n)[2] for n in sorted(SPLIT[0])}; json.dump(H, open(f"{D}/clean_hashes.json", "w"), indent=1); [print(n, h["n"], h["p"], h["X"][:12], h["y"][:12]) for n, h in H.items()]
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
