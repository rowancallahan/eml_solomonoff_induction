import pandas as pd, sys
d=pd.read_json(sys.argv[1],lines=True); d["law"]=[str(k).split("/")[0] if b in("paper","grouped") else b for b,k in zip(d.block,d.key)]; d["sd"]=[float(str(k).split("/")[1]) if b in("paper","grouped") else -1 for b,k in zip(d.block,d.key)]
d["len_"]=(d.mse_in<1e-4); d["right"]=d.right.astype(bool)
print(d[["mse_in","mse_ex","right","length","secs","rmse_heldout"]].isna().sum().to_dict())
a=dict(n=("right","size"),right=("right","sum"),close=("len_","sum"),mse=("mse_in","median"),mse_mean=("mse_in","mean"),mae=("mae_in","mean"),ex=("mse_ex","median"),length=("length","median"),secs=("secs","median"),held=("rmse_heldout","mean"))
pd.options.display.width=220; pd.options.display.max_columns=30
print(d.groupby(["block","law","sd"],sort=False).agg(**a).sort_index().to_string(float_format=lambda v:f"{v:.3g}")); print(d.groupby("block").agg(**a).to_string(float_format=lambda v:f"{v:.3g}"))
for b in("paper","grouped"):
  for r in d[(d.block==b)&~d.right].sort_values("key").itertuples(): print(b,r.key,f"{r.mse_in:.1e}",r.expr[:170])
