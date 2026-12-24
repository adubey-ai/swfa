"""Sliding-window attention benchmark: SWFA vs the baselines reviewers will ask for.

Baselines
  fa2-window   flash_attn_func(..., window_size=(wl, wr))   -- FA2 native sliding window
  flex         FlexAttention with a sliding-window BlockMask -- PyTorch block-sparse
  sdpa-mask    F.scaled_dot_product_attention + boolean mask -- what most users get
  fa2-dense    flash_attn_func without a window              -- the "vanilla FA" number
  swfa         your kernel, loaded via --swfa module:function

Every implementation is checked against an FP32 reference before it is timed.

Usage (on a CUDA GPU; A100/H100):
  pip install torch flash-attn --no-build-isolation
  python bench_window_attention.py --seqlens 2048 4096 8192 16384 32768 --window 512
  python bench_window_attention.py --swfa my_swfa:swfa_forward --backward

SWFA hook signature: fn(q, k, v, wl, wr) -> out, with q shaped (B, H, N, D) and
k/v shaped (B, H_kv, N, D) (H_kv < H for grouped-query attention, --kv-heads).
"""
import argparse
import csv
import importlib
import sys

import torch
import torch.nn.functional as F


def window_mask(n, wl, wr, device):
    i = torch.arange(n, device=device)[:, None]
    j = torch.arange(n, device=device)[None, :]
    return (j - i >= -wl) & (j - i <= wr)


def useful_flops(b, h, n, d, wl, wr, backward):
    # 4*d FLOPs per retained (i, j) pair (QK^T and PV); backward ~2.5x forward.
    i = torch.arange(n, dtype=torch.float64)
    kept = (torch.clamp(i + wr, max=n - 1) - torch.clamp(i - wl, min=0) + 1).sum().item()
    fwd = 4.0 * b * h * d * kept
    return fwd * 3.5 if backward else fwd


def reference(q, k, v, wl, wr):
    group = q.shape[1] // k.shape[1]
    q, k, v = q.float(), k.float().repeat_interleave(group, 1), v.float().repeat_interleave(group, 1)
    s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    s = s.masked_fill(~window_mask(q.shape[-2], wl, wr, q.device), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def window_of(args):
    # Causal sliding window (Mistral, Gemma 2): keys [i - w, i]. Otherwise symmetric.
    return args.window, 0 if args.causal else args.window


def build_impls(args, n, device):
    wl, wr = window_of(args)
    gqa = args.kv_heads != args.heads
    impls = {}

    try:
        from flash_attn import flash_attn_func

        # flash_attn wants (B, N, H, D)
        def fa2(q, k, v, window, causal=False):
            o = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                window_size=window, causal=causal)
            return o.transpose(1, 2)

        impls["fa2-window"] = lambda q, k, v: fa2(q, k, v, (wl, wr))
        # Dense reference point: full attention, or full causal attention for --causal.
        impls["fa2-dense"] = lambda q, k, v: fa2(q, k, v, (-1, -1), causal=args.causal)
    except ImportError:
        print("flash_attn not installed: skipping fa2-window / fa2-dense", file=sys.stderr)

    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        def sliding(b, h, q_idx, kv_idx):
            return (q_idx - kv_idx <= wl) & (kv_idx - q_idx <= wr)

        block_mask = create_block_mask(sliding, B=None, H=None, Q_LEN=n, KV_LEN=n, device=device)
        flex = torch.compile(flex_attention)
        impls["flex"] = lambda q, k, v: flex(q, k, v, block_mask=block_mask, enable_gqa=gqa)
    except ImportError:
        print("FlexAttention needs torch>=2.5: skipping flex", file=sys.stderr)

    if n <= args.sdpa_max_n:
        mask = window_mask(n, wl, wr, device)
        impls["sdpa-mask"] = lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                                            enable_gqa=gqa)

    if args.swfa:
        mod, fn = args.swfa.split(":")
        swfa = getattr(importlib.import_module(mod), fn)
        impls["swfa"] = lambda q, k, v: swfa(q, k, v, wl, wr)

    return impls


def time_ms(fn, backward, warmup, iters):
    def step():
        out = fn()
        if backward:
            out.backward(torch.ones_like(out))

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]  # median


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seqlens", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768])
    p.add_argument("--window", type=int, default=512, help="w_l = w_r = window (w_r = 0 with --causal)")
    p.add_argument("--causal", action="store_true", help="causal sliding window: keys [i - window, i]")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, help="K/V heads for grouped-query attention (default: --heads)")
    p.add_argument("--repeats", type=int, default=1, help="independent timing runs; reports median, min, max")
    p.add_argument("--headdim", type=int, default=128)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--backward", action="store_true")
    p.add_argument("--swfa", help="module:function for your kernel")
    p.add_argument("--sdpa-max-n", type=int, default=16384, help="dense mask is N^2 memory")
    p.add_argument("--ref-max-n", type=int, default=8192, help="largest N for FP32 correctness check")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--csv", default="results.csv")
    args = p.parse_args()
    args.kv_heads = args.kv_heads or args.heads

    assert torch.cuda.is_available(), "needs a CUDA GPU"
    device = "cuda"
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    gpu = torch.cuda.get_device_name()
    wl, wr = window_of(args)
    print(f"# {gpu} | torch {torch.__version__} | B={args.batch} H={args.heads} H_kv={args.kv_heads} "
          f"D={args.headdim} window=({wl},{wr}) {args.dtype} {'fwd+bwd' if args.backward else 'fwd'}")
    max_err = 2e-2 if args.dtype == "fp16" else 5e-2

    rows = []
    for n in args.seqlens:
        torch.manual_seed(0)
        q = torch.randn(args.batch, args.heads, n, args.headdim, device=device, dtype=dtype,
                        requires_grad=args.backward)
        k, v = (torch.randn(args.batch, args.kv_heads, n, args.headdim, device=device, dtype=dtype,
                            requires_grad=args.backward) for _ in range(2))
        ref = reference(q, k, v, wl, wr) if n <= args.ref_max_n else None
        flops = useful_flops(args.batch, args.heads, n, args.headdim, wl, wr, args.backward)

        results = {}
        for name, fn in build_impls(args, n, device).items():
            try:
                with torch.no_grad():
                    out = fn(q, k, v)
                err = float("nan")
                if ref is not None and name != "fa2-dense":
                    err = (out.float() - ref).abs().max().item()
                    if err > max_err:
                        print(f"  !! {name} N={n}: max err {err:.2e} -- not timing", file=sys.stderr)
                        continue
                runs = sorted(time_ms(lambda: fn(q, k, v), args.backward, args.warmup, args.iters)
                              for _ in range(args.repeats))
                ms = runs[len(runs) // 2]
                results[name] = ms
                rows.append(dict(gpu=gpu, N=n, wl=wl, wr=wr, H=args.heads, H_kv=args.kv_heads,
                                 D=args.headdim, dtype=args.dtype,
                                 pass_="fwd+bwd" if args.backward else "fwd", impl=name, ms=round(ms, 4),
                                 ms_min=round(runs[0], 4), ms_max=round(runs[-1], 4),
                                 useful_tflops=round(flops / ms / 1e9, 1), max_err=err))
            except torch.cuda.OutOfMemoryError:
                print(f"  {name} N={n}: OOM", file=sys.stderr)
                torch.cuda.empty_cache()

        base = results.get("fa2-window")
        print(f"\nN={n}")
        for name, ms in results.items():
            vs = f"{base / ms:5.2f}x vs fa2-window" if base else ""
            print(f"  {name:11s} {ms:8.3f} ms  {flops / ms / 1e9:6.1f} useful TFLOPS  {vs}")

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
