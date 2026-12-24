"""What can be tested of the CUDA side of gpu_pilot.py without a GPU.   usage: CODE= GAUDIT= python diag/gpu_traps.py
1 every tensor that arms 1, 2 and finish make names its device; 2 arm 1's loss and the evidence on fake CUDA tensors (torch raises when devices are mixed; the backward pass needs a real device); 3 dtypes: float32 stays float32; 4 peak memory of one full default batch, measured on the CPU."""
import sys, time, argparse, threading, numpy as np, torch, gpu_pilot as G; from torch.overrides import TorchFunctionMode
FACT = {getattr(torch, n) for n in "tensor as_tensor zeros ones empty full arange linspace rand randn randint eye".split()}; cpu = torch.device("cpu"); seen = {}
class Named(TorchFunctionMode):
    def __torch_function__(s, f, types, args=(), kw=None):
        kw = kw or {}
        if f in FACT: assert kw.get("device") is not None, (f.__name__, "without device"); seen[f.__name__] = seen.get(f.__name__, 0) + 1
        r = f(*args, **kw); assert not (isinstance(r, torch.Tensor) and r.dtype == torch.float64 and s.f32), (f, "float64 in the screen"); return r
def rss(): return int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1]) / 2 ** 20
def peak(f):  # largest resident memory while f runs, above the start (GB)
    b, m, on = rss(), [0.], [True]
    def w():
        while on[0]: m[0] = max(m[0], rss() - b); time.sleep(.005)
    t = threading.Thread(target=w); t.start(); r = f(); on[0] = False; t.join(); return m[0], r
m = G.I.Model(*G.law(850_068), "normal"); m.t_end = np.inf; ns = lambda **k: argparse.Namespace(**dict(seed=0, depth=4, length=15, steps=30, batch=200) | k); assert m.p == 4
for arm in (G.arm2, G.arm1):
    mode = Named(); mode.f32 = True
    with mode: r, n = arm(m, cpu, time.time() + 2, ns(batch=2000 if arm is G.arm2 else 100))
    print(arm.__name__, "every tensor names its device, float32 throughout:", seen, flush=True); seen.clear()
from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode(allow_non_fake_inputs=False):
    d = torch.device("cuda:0"); B, k = 10_000, 15; R = lambda *s: torch.empty(s, device=d); X = R(m.p + 1, m.N); q = [R(B, k, 2), R(B, k, 2), R(B, k, 2), R(B, k, 2, m.p + 1), R(B, k, 2)];
    for hard in (False, True): f, used, ok = G.forward(q, X, 4, .5, hard); loss = G.soft_score(m, X, f, used); assert loss.device == d and loss.dtype == torch.float32 and loss.shape == (B,)
    C = R(1000, 4, m.N); e = G.evidence(m, C, torch.ones((1000, 4), device=d) > 0, torch.zeros(1000, device=d)); assert e.device == d and e.dtype == torch.float32
    try: X + torch.empty(1, 1, device=cpu); raise SystemExit("fake tensors do not catch mixed devices")
    except RuntimeError as x: assert "device" in str(x)
print("arm 1 loss and the evidence on fake CUDA tensors: no mixed devices (a mixed pair does raise)", flush=True)
for name, arm, a in (("arm 2, 200,000 forests", G.arm2, ns(batch=200_000)), ("arm 1, 10,000 starts", G.arm1, ns(batch=10_000, steps=6))): t = time.time(); g, (r, n) = peak(lambda: arm(m, cpu, time.time() + .1, a)); print(f"{name}: peak {g:.1f} GB, {time.time() - t:.0f} s on one core", flush=True); assert g < 28, "too close to 40 GB"
print("TRAPS PASSED")
