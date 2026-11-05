"""Correctness and CUDA-graph check of submission.py against the judge's reference, on any GPU.

python test_local.py [file]   (default submission.py); prints one line per case.
"""

import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ref"))
import reference as ref  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "submission.py")
spec = importlib.util.spec_from_file_location("sub", path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

TESTS = [dict(bs=4, sharding="ep8", seed=11), dict(bs=33, sharding="ep8", seed=12),
         dict(bs=257, sharding="ep8", seed=13), dict(bs=128, sharding="ep8", seed=14, dist="skewed"),
         dict(bs=1, sharding="ep8", seed=15)]
SCORED = [dict(bs=b, sharding="ep8", seed=400 + j) for j, b in enumerate((1, 16, 32, 8, 128, 256), 1)]

t0 = time.time()
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
torch.cuda.synchronize()
print(f"weights + prepare {time.time() - t0:.1f}s", flush=True)

ok_all = True
for case in TESTS + SCORED:
    data = ref.generate_input(**case)
    out = sub.kernel_fn(data, state)
    torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, out, weights)
    ok_all &= ok
    print(("PASS" if ok else "FAIL"), case, msg, flush=True)

# CUDA graph: capture on one input, replay on fresh inputs copied in, as the judge does.
for case in SCORED:
    data = ref.generate_input(**case)
    static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            sub.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(static, state)
    fresh = ref.generate_input(**{**case, "seed": case["seed"] + 1000})
    for k, v in fresh.items():
        if torch.is_tensor(v):
            static[k].copy_(v)
    g.replay()
    torch.cuda.synchronize()
    ok, msg = ref.check_implementation(fresh, out, weights)
    ok_all &= ok
    t = []
    for _ in range(20):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        t.append(a.elapsed_time(b) * 1000)
    t.sort()
    print(("PASS" if ok else "FAIL"), "graph", case["bs"], msg, f"replay {t[len(t) // 2]:.1f} us (this GPU)", flush=True)

print("ALL PASS" if ok_all else "SOME FAILED")
