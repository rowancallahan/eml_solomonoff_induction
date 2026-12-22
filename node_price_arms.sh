# usage: bash node_price_arms.sh DIR  -> DIR/today (f258d6a, branch synthesis) and DIR/nodes (the same with one bit per EML node, notes/patches/node_prices.patch)
set -e; for a in today nodes; do mkdir -p $1/$a; for f in graph_eml model infer bench_unified; do git show f258d6a:$f.py > $1/$a/$f.py; done; done
patch -s -d $1/nodes -p1 < notes/patches/node_prices.patch
