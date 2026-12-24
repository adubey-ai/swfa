"""End-to-end training throughput with causal sliding-window attention.

A GPT-style decoder (12 layers, d_model=1024, 8 heads of dim 128) is trained
on a fixed random batch with each attention implementation swapped in. We
report tokens/s and the loss after a fixed number of steps from the same seed:
equal losses confirm the implementations are interchangeable in training.

  python bench_e2e.py --seqlens 4096 8192 16384 --window 512 --csv results_e2e.csv
"""
import argparse
import csv
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_attention(name, n, window, device):
    """Return fn(q, k, v) on (B, H, N, D) tensors, keys restricted to [i - window, i]."""
    if name == "swfa":
        from swfa_triton import swfa_forward
        return lambda q, k, v: swfa_forward(q, k, v, window, 0)
    if name in ("fa2-window", "fa2-dense"):
        from flash_attn import flash_attn_func
        win = (window, 0) if name == "fa2-window" else (-1, -1)

        def fa2(q, k, v):
            o = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                causal=True, window_size=win)
            return o.transpose(1, 2)
        return fa2
    if name == "flex":
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        def sliding_causal(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & (q_idx - kv_idx <= window)
        mask = create_block_mask(sliding_causal, B=None, H=None, Q_LEN=n, KV_LEN=n, device=device)
        flex = torch.compile(flex_attention)
        return lambda q, k, v: flex(q, k, v, block_mask=mask)
    raise ValueError(name)


class Block(nn.Module):
    def __init__(self, d, h, attn):
        super().__init__()
        self.h, self.attn = h, attn
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = self.attn(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(y)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, attn, vocab=32000, d=1024, h=8, layers=12, n=4096):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(n, d)
        self.blocks = nn.ModuleList(Block(d, h, attn) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def run(name, n, args):
    torch.manual_seed(0)
    attn = make_attention(name, n, args.window, "cuda")
    model = GPT(attn, n=n).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    amp_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler(enabled=args.dtype == "fp16")  # BF16 needs no loss scaling
    data = torch.randint(0, 32000, (args.batch, n + 1), device="cuda",
                         generator=torch.Generator("cuda").manual_seed(1))
    x, y = data[:, :-1], data[:, 1:]

    def step():
        with torch.autocast("cuda", dtype=amp_dtype):
            loss = F.cross_entropy(model(x).float().view(-1, 32000), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        loss = step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / args.steps
    return dict(impl=name, N=n, window=args.window, dtype=args.dtype, step_ms=round(dt * 1e3, 2),
                tokens_per_s=round(args.batch * n / dt), loss=round(loss.item(), 4),
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seqlens", type=int, nargs="+", default=[4096, 8192, 16384])
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--impls", nargs="+", default=["fa2-dense", "fa2-window", "flex", "swfa"])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16", help="autocast dtype")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--csv", default="results_e2e.csv")
    args = p.parse_args()

    print(f"# {torch.cuda.get_device_name()} | GPT 12L d1024 H8 D128 | causal window {args.window} | "
          f"{args.dtype} AMP")
    rows = []
    for n in args.seqlens:
        print(f"\nN={n}")
        for name in args.impls:
            torch.cuda.reset_peak_memory_stats()
            try:
                r = run(name, n, args)
            except torch.cuda.OutOfMemoryError:
                print(f"  {name:11s} OOM")
                torch.cuda.empty_cache()
                continue
            rows.append(r)
            print(f"  {name:11s} {r['step_ms']:9.2f} ms/step  {r['tokens_per_s']:8d} tok/s  "
                  f"loss {r['loss']:.4f}  mem {r['peak_mem_gb']} GB")
            torch.cuda.empty_cache()

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
