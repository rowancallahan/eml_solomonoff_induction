"""Side looks at the graded real TEST half, no verdict.  usage, in audit/: real_look.py OUT.json real_test_v3fix/measured.txt real_test_v3fix/real_map.json"""
import json,sys,numpy as np; import real_grade as R, posterior as PO
G=json.load(open(sys.argv[1])); E=R.table(G,"sq"); M=open(sys.argv[2]).read().split(); c=lambda v:min(1.,v)
H=json.load(open("../data_real_test/real_sha256.json")); N=json.load(open(sys.argv[3])); P={v:H[f"real_{int(k):02d}.npz"]["p"] for k,v in N.items()}
o=np.array([c(E["ours"][n]) for n in M]); w=np.array([P[n]>50 for n in M]); print("sets p>50:",w.sum())
for a in ("tabpfn_own","boom5_x_own","lasso_min_x_own","susie50_x_own","ridge_own","lasso_1se_x","operon","operon_default","pysr_pick","pysr_big","pysr"):
    v=np.array([c(E[a][n]) for n in M]); d=v-o; q=lambda k:"%+.3f [%+.3f,%+.3f]"%tuple(np.percentile(PO.error(d[k]),[50,2.5,97.5]))
    print(f"{a:16s} ours lower on {(d>0).sum():2d} of 19; mean diff {d.mean():+.3f}, median {np.median(d):+.3f}; p<=50 {q(~w)}; p>50 {q(w)}; without NIR {q(np.array([n!='NIR' for n in M]))}")
