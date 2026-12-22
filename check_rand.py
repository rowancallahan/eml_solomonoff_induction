"""Seed-range asserts of bench_rand.py (no draw is generated: only seed_ok is called)."""
import bench_rand as BR
for BR.VAL in (False, True):
    ok = {g: [s for s in (-1, 0, 299, 50_000, 899_999, 900_000, 900_099, 900_100, 900_199, 900_200, 10 ** 6) if BR.seed_ok(s, g)] for g in ("rand", "classic")}
    assert ok == ({"rand": [900_000, 900_099, 900_100, 900_199], "classic": [900_000, 900_099]} if BR.VAL else {g: [0, 299, 50_000, 899_999] for g in ok}), ok
print("seed ranges ok")
