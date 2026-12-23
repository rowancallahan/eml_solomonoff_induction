"""python export_states.py OUT.jsonl.gz STATES_DIR .. : the up to 400 best scored finite states per family set (decide.py's pickles) as rows seed, noise, N, lp [= lev + lpr], lpr, states [(top, trees, v)]"""
import sys, json, gzip, pickle, glob
with gzip.open(sys.argv[1], "wt") as o:
    for f in sorted(f for d in sys.argv[2:] for f in glob.glob(d + "/*.pkl")):
        z = pickle.load(open(f, "rb")); S = z["states"]; lp = [float(s[2] + s[3]) for s in S]; assert lp == sorted(lp, reverse=True), f
        o.write(json.dumps(dict(seed=z["seed"], noise=z["noise"], lp=lp, lpr=[float(s[3]) for s in S], states=[(int(s[0]), repr(s[1]), [float(q) for q in s[4]]) for s in S])) + "\n")
