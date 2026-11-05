"""The decode layer against the judge's reference (13 tests + 12 scored shapes), Marlin replaced by a
PyTorch MoE stand-in (the Marlin path is checked on its own problem); FA3 off (not on this GPU)."""
import importlib.util, os, sys, types
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
for name in ["sgl_kernel", "sgl_kernel.scalar_type", "sglang", "sglang.kernels", "sglang.kernels.ops",
             "sglang.kernels.ops.activation", "sglang.kernels.ops.activation.activation", "sglang.kernels.ops.moe",
             "sglang.kernels.ops.moe.moe_wna16_marlin", "sglang.srt", "sglang.srt.layers",
             "sglang.srt.layers.quantization", "sglang.srt.layers.quantization.marlin_utils",
             "sglang.srt.layers.quantization.marlin_utils_fp4"]:
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["sgl_kernel.scalar_type"].scalar_types = None
sys.modules["sglang.kernels.ops.activation.activation"].silu_and_mul = None
sys.modules["sglang.kernels.ops.moe.moe_wna16_marlin"].moe_wna16_marlin_gemm = None
sys.modules["sglang.srt.layers.quantization.marlin_utils"].marlin_make_workspace = None
sys.modules["sglang.srt.layers.quantization.marlin_utils_fp4"].prepare_moe_nvfp4_layer_for_marlin = None
sys.path.insert(0, os.path.join(HERE, "ref"))
import reference as ref
from nvfp4 import dequantize
spec = importlib.util.spec_from_file_location("sub", os.path.join(HERE, "submission.py"))
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.FA3_MIN_BATCH = 1 << 30


def moe_prepare(w):
    # Dequantized once: the stand-in must be capturable (no host syncs, no data-dependent shapes).
    return {"w13": [dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).to(torch.bfloat16) for e in range(32)],
            "w2": [dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).to(torch.bfloat16) for e in range(32)],
            "g": (1 + w["post_norm_w"].float()), "start": 0, "count": 32}


def moe_fn(data, state, opts=None, aligned=None):
    x = data["hidden_states"]; ids = data["topk_ids"].long(); tw = data["topk_weights"]
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(32):
        g = (tw * (ids == e)).sum(-1)
        hh = x @ state["w13"][e].T
        inter = torch.nn.functional.silu(hh[:, :4096].float()) * hh[:, 4096:].float()
        y = (inter.to(torch.bfloat16) @ state["w2"][e].T).float() * state["g"]
        y = y.to(torch.bfloat16).float(); y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out += g[:, None] * y
    return out.to(torch.bfloat16)


sub.moe_prepare, sub.moe_fn = moe_prepare, moe_fn
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
TESTS = [dict(batch=1, ctx=10, layer="sliding"), dict(batch=1, ctx=3000, layer="full"),
         dict(batch=8, ctx=2047, layer="sliding"), dict(batch=9, ctx=5000, layer="sliding", spread="mixed", page=1),
         dict(batch=3, ctx=6000, layer="full", q_len=8, dist="outliers"),
         dict(batch=5, ctx=5000, layer="sliding", q_len=8, spread="mixed", page=1),
         dict(batch=33, ctx=20000, layer="full", spread="mixed", page=1),
         dict(batch=2, ctx=300000, layer="sliding", q_len=8),
         dict(batch=1, ctx=1048576, layer="full", q_len=8),
         dict(batch=4, ctx=7000, layer="sliding", q_len=8, page=1, kv_scale=0.015625),
         dict(batch=1, ctx=80000, layer="full", dist="soft", page=1),
         dict(batch=4, ctx=6000, layer="sliding", q_len=8, dist="soft"),
         dict(batch=16, ctx=20000, layer="full", spread="mixed", dist="soft", page=1)]
SCORED = []
for b, lq in ((1, 1), (16, 1), (32, 1), (1, 8), (16, 8), (32, 8)):
    for layer in ("sliding", "full"):
        c = dict(batch=b, ctx=80000, layer=layer, page=1, dist="soft", q_len=lq)
        if b > 1: c["spread"] = "agentic"
        SCORED.append(c)
quick = "quick" in sys.argv
cases = TESTS[:4] + SCORED[:2] if quick else TESTS + SCORED
ok = True
for n, case in enumerate(cases):
    data = ref.generate_input(seed=40 + n, **case)
    out = sub.kernel_fn(data, state)
    torch.cuda.synchronize()
    good, msg = ref.check_implementation(data, ref.collect(data, out), weights)
    ok &= good
    print("PASS" if good else "FAIL", case, msg[:150], flush=True)
    del data, out
    torch.cuda.empty_cache()
print("ALL PASS" if ok else "SOME FAILED")
