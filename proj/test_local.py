"""Correctness and CUDA-graph check of the projection submission against the judge's reference."""

import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ref"))
import reference as ref  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "submission.py")
spec = importlib.util.spec_from_file_location("sub", path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

TESTS = [dict(m=1, layer="qkv_gate"), dict(m=7, layer="pooler"), dict(m=33, layer="o"), dict(m=130, layer="unpooler"),
         dict(m=5, layer="unpooler"), dict(m=8, layer="router"), dict(m=9, layer="router", dist="outliers"),
         dict(m=512, layer="qkv_gate", dist="outliers"), dict(m=1000, layer="unpooler", dist="outliers")]
SCORED = [dict(m=m, layer=l) for m in (1, 16, 32, 8, 128, 256) for l in ("qkv_gate", "o", "pooler", "unpooler", "router")]

weights = ref.generate_weights(ref.WEIGHTS_SEED if hasattr(ref, "WEIGHTS_SEED") else 0)
state = sub.prepare(weights)
ok_all = True
for i, case in enumerate(TESTS + SCORED):
    data = ref.generate_input(seed=50 + i, **case)
    out = sub.kernel_fn(data, state)
    torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, out, weights)
    ok_all &= ok
    if not ok or i < len(TESTS):
        print("PASS" if ok else "FAIL", case, msg, flush=True)
print("scored shapes:", "all pass" if ok_all else "see above")
for case in SCORED[:15]:
    data = ref.generate_input(seed=900, **case)
    static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sub.kernel_fn(static, state); sub.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(static, state)
    fresh = ref.generate_input(seed=901, **case)
    static["x"].copy_(fresh["x"])
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ok, msg = ref.check_implementation(fresh, out, weights)
    ok_all &= ok
    print("PASS" if ok else "FAIL", "graph x3", case, msg[:50], flush=True)
print("ALL PASS" if ok_all else "SOME FAILED")
