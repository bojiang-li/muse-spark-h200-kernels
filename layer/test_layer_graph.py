"""Capture kernel_fn (two streams inside) as a CUDA graph, replay it on fresh inputs, check."""
import importlib.util, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "test_layer.py")).read().split("weights = ref.generate_weights")[0])
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
ok = True
for n, case in enumerate([dict(batch=1, ctx=80000, layer="sliding", page=1, dist="soft"),
                          dict(batch=16, ctx=20000, layer="full", spread="mixed", dist="soft", page=1),
                          dict(batch=4, ctx=6000, layer="sliding", q_len=8, dist="soft")]):
    data = ref.generate_input(seed=70 + n, **case)
    static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sub.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(static, state)
    fresh = ref.generate_input(seed=170 + n, **case)
    for k, v in fresh.items():
        if torch.is_tensor(v):
            static[k].copy_(v)
    g.replay(); g.replay()
    torch.cuda.synchronize()
    # The cache rows were written twice with the same values; the reference reads past rows only.
    chk = {**fresh, "k_cache": static["k_cache"], "v_cache": static["v_cache"]}
    good, msg = ref.check_implementation(chk, ref.collect(chk, out), weights)
    ok &= good
    print("PASS" if good else "FAIL", "graph", case, msg[:120], flush=True)
print("ALL PASS" if ok else "SOME FAILED")
