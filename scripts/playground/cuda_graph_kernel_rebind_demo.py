"""Rebind one kernel in every captured CUDA graph of a running engine, then roll it back.

    SGLANG_ENABLE_CUDA_GRAPH_REBIND=1 python scripts/playground/cuda_graph_kernel_rebind_demo.py --model-path Qwen/Qwen3-0.6B

The SiLU act_and_mul kernel in all decode and prefill graphs is pointed at the GELU-tanh instantiation of the same
JIT template (same arguments and launch shape), without recapture. Greedy outputs change; after the rollback they
equal the first run again.
"""

import argparse
import os

os.environ.setdefault("SGLANG_ENABLE_CUDA_GRAPH_REBIND", "1")

import sglang as sgl  # noqa: E402

ACT = "sglang.kernels.ops.activation.activation"
PROMPTS = [
    f"Question {i}: explain step by step why the sky looks blue, then summarize it in one sentence."
    for i in range(24)
]


def generate(llm):
    out = llm.generate(PROMPTS, {"temperature": 0, "max_new_tokens": 32})
    return [o["text"] for o in out]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="Qwen/Qwen3-0.6B")
    p.add_argument("--intermediate-size", type=int, default=3072)
    p.add_argument("--load-format", default="auto")
    args = p.parse_args()
    llm = sgl.Engine(
        model_path=args.model_path,
        load_format=args.load_format,
        disable_flashinfer_autotune=True,
    )
    base = generate(llm)
    llm.collective_rpc(
        "rebind_kernel",
        old=f"{ACT}:silu_and_mul",
        new=f"{ACT}:gelu_tanh_and_mul",
        call_site="sglang.srt.layers.activation:silu_and_mul",
        sample_shape=[8, 2 * args.intermediate_size],
        # both instantiations wait for their producer (PDLWaitPrimary), so PDL in-edges are safe
        assume_pdl_safe=True,
    )
    swapped = generate(llm)
    llm.collective_rpc("rollback_kernel_rebind")
    back = generate(llm)
    changed = sum(a != b for a, b in zip(base, swapped))
    restored = sum(a == b for a, b in zip(base, back))
    print(
        f"outputs changed by the rebind: {changed}/{len(PROMPTS)}; equal to the first run after rollback: {restored}/{len(PROMPTS)}"
    )
    print("first prompt before:", base[0][:80].replace("\n", " "))
    print("first prompt swapped:", swapped[0][:80].replace("\n", " "))
    llm.shutdown()


if __name__ == "__main__":
    main()
