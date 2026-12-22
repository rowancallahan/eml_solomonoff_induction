"""Seed-range asserts of bench_rand.py (no draw is generated: only seed_ok is called)."""
import bench_rand as BR
for BR.VAL in (False, True):
    ok = {g: [s for s in (-1, 0, 299, 50_000, 899_999, 900_000, 900_999, 901_000, 901_199, 901_200, 901_999, 902_000, 902_099, 902_100, 10 ** 6) if BR.seed_ok(s, g)] for g in ("rand", "classic")}
    assert ok == ({"rand": [901_000, 901_199], "classic": [902_000, 902_099]} if BR.VAL else {g: [0, 299, 50_000, 899_999] for g in ok}), ok
print("seed ranges ok")
