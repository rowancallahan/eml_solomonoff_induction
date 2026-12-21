"""Prefix-free code for the constants of an EML program (lengths proved Kraft in lean/EmlProofs/Codes.lean).
  rational p/q : '0'  sign gamma(|p|+1) gamma(q)                      (lowest terms)
  dyadic float : '10' gamma(k+1) [k mantissa bits m] sign gamma(zigzag(e)+1)   = +-(1 + m/2^k) 2^e
  pi           : '11'
A fitted constant (value, posterior sd) is snapped to the codeword c minimising
  len(c) + (c - value)^2 / (2 sd^2 ln 2)   bits   (two-part MDL: prior bits + likelihood bits lost by rounding)."""
import math
from fractions import Fraction

QMAX, KMAX = 64, 52          # rationals tried: q <= QMAX; float precisions tried: k <= KMAX mantissa bits
PI = '11'

def gamma(n):                # Elias gamma, n >= 1: 2 floor(log2 n) + 1 bits
    assert n >= 1
    b = bin(n)[2:]
    return '0' * (len(b) - 1) + b

def zigzag(e): return 2 * e if e >= 0 else -2 * e - 1

def word_rational(p, q):
    assert q >= 1 and math.gcd(p, q) == 1
    return '0' + '01'[p < 0] + gamma(abs(p) + 1) + gamma(q)

def word_dyadic(k, m, neg, e):
    assert 0 <= m < 2 ** k
    return '10' + gamma(k + 1) + bin(2 ** k + m)[3:] + '01'[neg] + gamma(zigzag(e) + 1)

def bits_rational(p, q): return len(word_rational(p, q))

def snap(value, sd):
    """(bits, codeword value) of the best codeword for a constant with posterior N(value, sd^2)."""
    assert math.isfinite(value) and sd > 0
    cands = [(len(PI), math.pi)]
    for q in range(1, QMAX + 1):
        p = round(value * q)
        if math.gcd(p, q) == 1: cands.append((bits_rational(p, q), p / q))
    if value != 0:
        f, E = math.frexp(abs(value))                            # |value| = f 2^E, 1/2 <= f < 1
        for k in range(KMAX + 1):
            m = round((2 * f - 1) * 2 ** k)                      # m == 2^k means the mantissa rounded up to 2
            e, m = E - 1 + (m >> k), m & (2 ** k - 1)
            cands.append((len(word_dyadic(k, m, value < 0, e)), math.copysign((1 + m / 2 ** k) * 2.0 ** e, value)))
    return min(cands, key=lambda c: c[0] + (c[1] - value) ** 2 / (2 * sd * sd * math.log(2)))

def bits_const(value, sd): return snap(value, sd)[0]

def kraft_check(P=40, Q=40, K=7, E=12):
    """Numeric Kraft + prefix-freeness on a finite part of the code. Returns the partial Kraft sum."""
    words = [PI] + [word_rational(p, q) for q in range(1, Q + 1) for p in range(-P, P + 1) if math.gcd(p, q) == 1]
    words += [word_dyadic(k, m, s, e) for k in range(K + 1) for m in range(2 ** k) for s in (0, 1) for e in range(-E, E + 1)]
    words.sort()
    assert not any(b.startswith(a) for a, b in zip(words, words[1:])), "not prefix-free"   # adjacent check suffices
    total = sum(Fraction(1, 2 ** len(w)) for w in words)
    assert total <= 1
    return float(total)

if __name__ == "__main__":
    assert bits_rational(2, 3) == 8 and bits_rational(0, 1) == 4 and bits_rational(-1, 1) == 6
    assert snap(0.75, 1e-9) == (10, 0.75) and snap(2 / 3, 1e-9) == (8, 2 / 3) and snap(math.pi, 1e-9) == (2, math.pi)
    assert snap(6.674e-11, 1e-30)[1] == 6.674e-11                # every float is a codeword (k = 52)
    print("partial Kraft sum:", kraft_check())
    # MDL asymptotics: for a generic constant the code length grows like 1/2 log2 N
    xs = [1 + (i + 0.5) / 300 for i in range(300)]
    mean = lambda N: sum(bits_const(x, x / math.sqrt(N)) for x in xs) / len(xs)
    slope = (mean(1e10) - mean(1e2)) / math.log2(1e8)
    print("slope of bits vs log2 N (N = 1e2 .. 1e10):", round(slope, 3))
    assert 0.5 <= slope < 0.7                                    # 1/2 + the O(log log N) cost of coding k
    print("| constant | N | 1/2 log2 N | bits, sd=|c|/sqrt(N) | snapped to | bits, sd=0.1|c|/sqrt(N) | snapped to |\n|---|---|---|---|---|---|---|")
    for c in (6.674e-11, 0.75, 2 / 3, 4.76, math.pi, 1.0):
        for N in (200, 1000, 10000):
            (b1, c1), (b2, c2) = snap(c, abs(c) / math.sqrt(N)), snap(c, 0.1 * abs(c) / math.sqrt(N))
            print(f"| {c:.4g} | {N} | {0.5 * math.log2(N):.1f} | {b1} | {c1:.6g} | {b2} | {c2:.6g} |")
