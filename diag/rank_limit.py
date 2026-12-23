"""How many scored states sit next to the rank limit: every state with free constants of the stored caches (DUMP) refitted from its own constants.   usage: BLOCK= DUMP= python diag/rank_limit.py K/N"""
import sys, os, glob, pickle, json; sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; sys.argv, A = sys.argv[:1] + ["x"], sys.argv[1]
import periodic_diag as D, model as M, infer as I, numpy as np
k, n = map(int, A.split("/")); c = dict(files=0, states=0, lost=0, moved=0, answers=0, answer_lost=0, lost_within_20=0); who = []
for f in sorted(glob.glob(f"{os.environ['DUMP']}/*.pkl"))[k::n]:
    s, nz = os.path.basename(f).split(".")[:2]; X, y = D.data(int(s)); m = I.Model(X, y, nz); C = [q for q in pickle.load(open(f, "rb")) if np.isfinite(q[2]) and q[1]]; top = max(q[2] + q[3] for q in C); c["files"] += 1
    for q in C:
        K = len(q[1])
        if not sum(map(M.nth, q[1])): continue
        l = m.fit(q[0], q[1], np.array(q[4])[1 + K:])[0]; best = q[2] + q[3] == top; c["states"] += 1; c["answers"] += best; c["lost"] += not np.isfinite(l); c["moved"] += bool(np.isfinite(l) and abs(l - q[2]) > .5); c["lost_within_20"] += bool(not np.isfinite(l) and q[2] + q[3] > top - 20)
        if best and not np.isfinite(l): c["answer_lost"] += 1; who.append(f"{s}.{nz}")
print(json.dumps(c | dict(who=who), default=int))
