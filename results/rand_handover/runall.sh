cd /home/user/eml_solomonoff_induction
for k in 0 1 2 3; do SHARD=$k/4 python bench_rand.py rand 0 300 > /tmp/claude-0/s/651243966574/rr_$k.jsonl 2> /tmp/claude-0/s/651243966574/rr_$k.err & done; wait
for k in 0 1 2 3; do SHARD=$k/4 python bench_rand.py classic 50000 50120 > /tmp/claude-0/s/651243966574/rc_$k.jsonl 2> /tmp/claude-0/s/651243966574/rc_$k.err & done; wait
