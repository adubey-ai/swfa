# SWFA: Sliding Window Flash Attention

A ~250-line Triton kernel for **sliding-window attention** (forward and backward,
grouped-query attention, FP16/BF16), built on one exact observation: whether a
tile of the attention matrix is inside, across, or outside the window band is
decided by two of its corners. That gives closed-form loop bounds that never
load out-of-window tiles and keep the inner loop **mask-free for ~78% of visited
tiles**.

Paper: *SWFA: Exact Tile Classification and Window Selection for Sliding-Window
Attention*, Adarsh Dubey, arXiv (link coming soon).

## Results (one A100-SXM4-40GB, PyTorch 2.8, Triton 3.4, flash-attn 2.8.3)

Forward latency in ms; symmetric window 512, 16 heads, d = 128, FP16
(`results/final/results_sym512_fwd.csv`):

| N | **SWFA** | FlashAttention-2 (window) | FlexAttention | FlashAttention-2 (dense) |
|---:|---:|---:|---:|---:|
| 2,048 | **0.234** | 0.265 | 0.262 | 0.337 |
| 8,192 | 0.628 | **0.563** | 0.676 | 2.708 |
| 32,768 | 2.217 | **1.994** | 2.344 | 40.889 |

Across every configuration measured (symmetric and causal windows from 256 to
4,096, d = 64 and 128, FP16 and BF16):

- **Forward pass:** 1.16–1.31× *faster* than FlashAttention-2's sliding-window
  kernel at head dim 64; 86–114% of its speed at head dim 128; 1.02–1.35×
  faster than FlexAttention.
- **Mistral-7B attention shape** (32 query / 8 KV heads, causal window 4,096,
  BF16): forward at 96–98% of FlashAttention-2.
- **Training (forward + backward):** 1.08–3.49× faster than FlexAttention and
  68–88% of FlashAttention-2. The remaining gap comes from the backward kernels
  recomputing QKᵀ, not from masking.
- **End-to-end GPT training** (12 layers, causal window 512): 94–96% of
  FlashAttention-2's throughput and up to 1.59× dense attention at 16K tokens.

Every number in the paper is in `results/final/`, produced by one run of
`run_final.sh` on one machine (median of 3 repeats; median run-to-run spread
0.4%).

## Quick start

```python
import torch
from swfa_triton import swfa_forward

B, H, H_kv, N, D = 1, 32, 8, 8192, 128
q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(B, H_kv, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(B, H_kv, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)

out = swfa_forward(q, k, v, 4096, 0)   # query i attends to keys [i - 4096, i]
out.sum().backward()                   # dq, dk, dv
```

- `q`: `(B, H, N, D)`; `k`, `v`: `(B, H_kv, N, D)` with `H` a multiple of `H_kv`
- `wl, wr`: window to the left and right; `wr = 0` gives a causal window
- FP16 or BF16, head dim 16–128, any `N` (no padding needed)

Requirements: a CUDA GPU (tested on A100), `torch>=2.5`, `triton`.

## Reproduce

| What | Command | Needs |
|---|---|---|
| Loop bounds are exact (exhaustive) | `python verify_bounds.py` | CPU only |
| Correctness vs FP32 reference: 16 configs, forward + gradients, FP16/BF16/GQA | `python swfa_triton.py` | GPU |
| One benchmark | `python bench_window_attention.py --swfa swfa_triton:swfa_forward [--backward] [--causal] [--window W] [--kv-heads H]` | GPU + `flash-attn` |
| End-to-end GPT training | `python bench_e2e.py --dtype bf16` | GPU + `flash-attn` |
| **Everything in the paper** (~1.5–2 h on an A100) | `bash run_final.sh` | fresh GPU box with `uv` |
| Attention-decay fit (Section 4) | `python decay_fit.py` | GPU + `transformers datasets` |

`run_final.sh` creates its own environment (PyTorch 2.8 + CUDA 12.8 + the
prebuilt flash-attn 2.8.3 wheel), stops if the self-test fails, and writes the
same CSVs that are in `results/final/`.

## Files

| File | Purpose |
|---|---|
| `swfa_triton.py` | The kernels (forward, dK/dV, dQ), autograd wrapper, and self-test |
| `verify_bounds.py` | CPU check that the loop bounds visit exactly the right tiles |
| `bench_window_attention.py` | Kernel benchmark vs FlashAttention-2, FlexAttention, SDPA |
| `bench_e2e.py` | End-to-end GPT training throughput |
| `decay_fit.py` | Attention weight vs distance on Qwen2.5-1.5B, power-law vs exponential fit |
| `run_final.sh` | Regenerates every result in the paper |
| `results/` | The raw CSVs and logs behind the paper |

## Limitations

Measured on A100 only (no H100 / FlashAttention-3 comparison yet). Training is
slower than FlashAttention-2 because the two backward kernels each recompute
QKᵀ; fusing dQ into the dK/dV kernel is the obvious next step.

## Citation

```bibtex
@misc{dubey2026swfa,
  title  = {SWFA: Exact Tile Classification and Window Selection for Sliding-Window Attention},
  author = {Dubey, Adarsh},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

MIT, see `LICENSE`.
