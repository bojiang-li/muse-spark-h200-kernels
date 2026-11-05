# muse-spark-h200-kernels

My kernels for the Muse Spark Open Kernel Challenge (Meta and Paradigm, kernel track, Oct 22 to Nov 4 2026). Everything runs on one H200 and is timed against SGLang's own kernels by the challenge judge.

Best scored runs, as speedup over SGLang:

    decode layer      1.33x   (overall board about 1050 of 1985)
    attention         1.43x
    routed experts    1.37x
    projections       1.12x

Each folder is one problem. `submission.py` is what the decode layer is built from, and `submission_board.py` (attention, experts) is the exact file behind that problem's own board score. `layer/build.py` merges the three sources, the glue kernels and `attn/full_decode.cu` into `layer/submission.py`, which is the file I submit for the layer.

The part that moved the layer most is `attn/full_decode.cu`, a CUDA kernel for full attention layers at decode time. The KV cache is FP8 with page size 1 and the pages are scattered, so the kernel gathers each key's whole 128 byte row with cp.async (eight threads per row) and XOR swizzles the rows in shared memory to kill bank conflicts. That took decode attention over 80K tokens of context from about 2 TB/s to about 3.1 TB/s. The rest of the layer gains come from fused glue: routing and the expert block layout on a side stream next to the pooler, and residual norms as 8 CTA clusters for small batches.

`experiments/` keeps a few kernels that worked but lost on the H200: an FP4 split K MoE kernel and a TMA fed one (Marlin stayed faster), a BF16 GEMV with lossless 12 bit weight compression (not faster than cuBLAS here), and an FP8 verify attention kernel (slower than FA3).

To run the tests, put the judge's files for each problem (`okc init <problem>`) in that folder's `ref/`, then `python test_local.py`. The layer tests stub out Marlin so they also run on GPUs without SGLang's kernels.

Apache 2.0, the license the challenge asks submissions to use.
