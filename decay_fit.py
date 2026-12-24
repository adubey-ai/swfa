"""Measure how attention weight decays with distance in a trained LLM.

For every layer, head and query of real text, we average the attention weight
A[i, i - delta] over i, for delta = 1 .. N-1. Key 0 (the attention sink,
Xiao et al. 2024) is excluded from the average and reported separately, since
it would otherwise dominate the tail. We then fit log A = log A0 - lambda * delta.

  pip install transformers datasets
  python decay_fit.py --model Qwen/Qwen2.5-1.5B --seqlen 2048 --docs 8
"""
import argparse
import csv
import math

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--docs", type=int, default=8)
    p.add_argument("--fit-max", type=int, default=2047, help="fit over delta in [1, fit-max]")
    p.add_argument("--csv", default="results_decay.csv")
    args = p.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = args.seqlen
    assert ids.numel() >= n * args.docs, "not enough text"

    # distance[i, j] = i - j for j >= 1 (sink column excluded), else -1
    i = torch.arange(n, device="cuda")[:, None]
    j = torch.arange(n, device="cuda")[None, :]
    dist = torch.where((j <= i) & (j >= 1), i - j, torch.full_like(i - j, -1)).flatten()
    keep = dist >= 0
    counts = torch.zeros(n, device="cuda", dtype=torch.float64).index_add_(
        0, dist[keep], torch.ones(int(keep.sum()), device="cuda", dtype=torch.float64))

    sums = torch.zeros(n, device="cuda", dtype=torch.float64)
    sink, maps = 0.0, 0
    with torch.no_grad():
        for d in range(args.docs):
            chunk = ids[d * n:(d + 1) * n][None].cuda()
            out = model(chunk, output_attentions=True)
            for a in out.attentions:                     # (1, H, n, n) per layer
                a = a[0].float().mean(0)                 # average over heads
                sums.index_add_(0, dist[keep], a.flatten()[keep].double())
                sink += a[1:, 0].mean().item()           # mass on key 0, queries i >= 1
                maps += 1
    mean_w = (sums / counts.clamp_min(1) / maps).cpu()
    sink /= maps

    delta = torch.arange(1, min(args.fit_max, n - 1) + 1)
    y = mean_w[delta]
    ok = y > 0
    x, ly = delta[ok].double(), y[ok].log()
    slope, icpt = torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], 1), ly[:, None]).solution[:, 0]
    pred = slope * x + icpt
    r2 = 1 - ((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()

    print(f"# {args.model}, {args.docs} x {n} tokens of wikitext-103 test, "
          f"{maps // args.docs} layers, heads averaged")
    print(f"exponential fit over delta in [1, {int(delta[-1])}]: "
          f"lambda = {-slope.item():.4g}, A0 = {math.exp(icpt.item()):.4g}, R^2 (log space) = {r2.item():.3f}")
    print(f"mean attention on the sink token (key 0): {sink:.3f}")
    for d in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2047]:
        if d < n:
            print(f"  delta={d:5d}  mean weight {mean_w[d].item():.3e}")

    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delta", "mean_weight"])
        w.writerows((d, f"{mean_w[d].item():.6e}") for d in range(1, n))
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
