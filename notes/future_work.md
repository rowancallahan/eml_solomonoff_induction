## Constant prior (deferred, agreed 2026-12-21)
- Constants restricted to rationals p/q (plus named e, pi, i), no free floats.
- Code length for p/q: Elias-style integer code, ~log2|p| + log2 q + 2 log2 log2 bits; max-denominator / bit-budget knob.
- Each constant takes the cheapest description by fit + bits. Assert Kraft (sum 2^-bits <= 1).
- With every code prefix-free, the prior is again 2^-(program bits + constant bits): Solomonoff restricted to EML programs.
