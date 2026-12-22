"""gate_ab.redo restricted to this host's draws 3070-3119, with this host's first-pass rows and factor."""
import builtins, sys; sys.path.insert(0, ".")
import gate_ab as g
rows0, mine = g.rows, f"{g.ROOT}/results/open_gate_2.jsonl"
g.range = lambda *a: builtins.range(3070, 3120)  # hit() loops over 3000-3119
g.original = lambda: rows0(mine)
g.rows = lambda f: rows0(f.replace("open_gate.jsonl", "open_gate_2.jsonl"))  # redo() takes F from open_gate.jsonl
assert len(rows0(mine)) == 100 and {r["F"] for r in rows0(mine)} == {1.306}
g.redo()
