"""Correctness and CUDA-graph check of the attention submission against the judge's reference.

python test_local.py [file] [quick]"""

import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ref"))
import reference as ref  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".py") else os.path.join(HERE, "submission.py")
quick = "quick" in sys.argv
spec = importlib.util.spec_from_file_location("sub", path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
try:
    import sgl_kernel  # noqa: F401
except ImportError:
    sub.FA3_MIN_BATCH = 1 << 30  # FA3 is only in the judge image

T = "tp8"
TESTS = [
    dict(batch=1, ctx=10, heads=T, layer="sliding"),
    dict(batch=3, ctx=2047, heads=T, layer="sliding"),
    dict(batch=5, ctx=5000, heads=T, layer="sliding", q_len=8, spread="mixed", page=1),
    dict(batch=4, ctx=3000, heads=T, layer="full"),
    dict(batch=8, ctx=8192, heads="dp", layer="full", spread="mixed"),
    dict(batch=2, ctx=100000, heads=T, layer="full", q_len=8, page=1),
    dict(batch=4, ctx=6000, heads=T, layer="sliding", dist="edges", page=1),
    dict(batch=4, ctx=6000, heads=T, layer="full", q_len=8, dist="edges"),
    dict(batch=1, ctx=1048576, heads=T, layer="full", q_len=8),
    dict(batch=3, ctx=4000, heads=T, layer="sliding", q_len=8, page=1, kv_scale=0.015625),
    dict(batch=2, ctx=9000, heads=T, layer="full", kv_scale=0.015625),
    dict(batch=4, ctx=80000, heads=T, layer="full", spread="mixed", dist="soft"),
    dict(batch=4, ctx=6000, heads=T, layer="sliding", q_len=8, dist="soft", page=1),
    dict(batch=2, ctx=20000, heads="dp", layer="full", q_len=8, dist="soft"),
    dict(batch=4, ctx=80000, heads=T, layer="full", spread="mixed", dist="coherent", page=1),
    dict(batch=2, ctx=20000, heads="dp", layer="full", q_len=8, dist="coherent"),
]
SCORED = []
for j, (b, lq) in enumerate([(1, 1), (16, 1), (32, 1), (1, 8), (16, 8), (32, 8)]):
    for layer, dist in (("sliding", "soft"), ("full", "coherent")):
        c = dict(batch=b, ctx=80000, heads=T, layer=layer, page=1, dist=dist, q_len=lq)
        if b > 1:
            c["spread"] = "agentic"
        SCORED.append(c)
if quick:
    TESTS, SCORED = TESTS[:4] + TESTS[6:8] + TESTS[9:10], SCORED[:2] + SCORED[6:8]

ok_all = True
for n, case in enumerate(TESTS + SCORED):
    data = ref.generate_input(seed=100 + n, **case)
    out = sub.kernel_fn(data)
    torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, ref.collect(data, out))
    ok_all &= ok
    print("PASS" if ok else "FAIL", case, msg, flush=True)
    del data, out
    torch.cuda.empty_cache()

for n, case in enumerate(SCORED[:4] if not quick else SCORED[:2]):
    data = ref.generate_input(seed=700 + n, **case)
    static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sub.kernel_fn(static)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(static)
    fresh = ref.generate_input(seed=800 + n, **case)
    for k, v in fresh.items():
        if torch.is_tensor(v):
            static[k].copy_(v)
    g.replay()
    torch.cuda.synchronize()
    view = {**static}
    ok, msg = ref.check_implementation({**fresh, "k_cache": static["k_cache"], "v_cache": static["v_cache"]},
                                       ref.collect({**fresh, "k_cache": static["k_cache"], "v_cache": static["v_cache"]}, out))
    ok_all &= ok
    t = []
    for _ in range(10):
        a, bb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); bb.record(); torch.cuda.synchronize()
        t.append(a.elapsed_time(bb) * 1000)
    t.sort()
    print("PASS" if ok else "FAIL", "graph", case["batch"], case["layer"], case.get("q_len", 1), msg[:60],
          f"replay {t[len(t) // 2]:.1f} us (this GPU)", flush=True)
    del data, static, fresh
    torch.cuda.empty_cache()
print("ALL PASS" if ok_all else "SOME FAILED")
