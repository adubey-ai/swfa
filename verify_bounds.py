"""Exhaustively check SWFA's closed-form loop bounds on the CPU (no GPU needed).

For every combination below, the three loop ranges [lo, mid_lo), [mid_lo, mid_hi),
[mid_hi, hi) must (a) visit exactly the blocks the window band reaches, in order,
without duplicates, and (b) put only fully-inside, in-bounds tiles in the
mask-free middle range. This mirrors the integer arithmetic in swfa_triton.py.

  python verify_bounds.py
"""


def cdiv(a, b):
    return -(-a // b)


NS = [1, 7, 45, 64, 100, 128, 130, 257, 1000]
WINDOWS = [(0, 0), (2, 2), (8, 2), (6, 0), (0, 6), (37, 91), (64, 64), (512, 512),
           (500, 500), (5000, 3)]


def check_query_side(N, BM, BN, WL, WR):
    """Forward pass and dQ: one query block [r0, r1], key blocks of width BN."""
    bad = 0
    for sm in range(cdiv(N, BM)):
        r0 = sm * BM
        r1 = min(r0 + BM, N) - 1
        lo = (max(r0 - WL, 0) // BN) * BN
        hi = min(r1 + WR, N - 1) + 1
        mid_lo = min(max(cdiv(max(r1 - WL, 0), BN) * BN, lo), hi)
        mid_hi = max(min((r0 + WR + 1) // BN, N // BN) * BN, mid_lo)
        starts = list(range(lo, mid_lo, BN)) + list(range(mid_lo, mid_hi, BN)) + list(range(mid_hi, hi, BN))
        need = {j // BN * BN for i in range(r0, r1 + 1) for j in range(max(0, i - WL), min(N - 1, i + WR) + 1)}
        bad += starts != list(range(lo, hi, BN)) or not need <= set(starts)
        bad += any(not (s + BN - 1 <= r0 + WR and s >= r1 - WL and s + BN - 1 < N)
                   for s in range(mid_lo, mid_hi, BN))
    return bad


def check_key_side(N, BM, BN, WL, WR):
    """dK/dV: one key block [c0, c1], query blocks of height BM."""
    bad = 0
    for sn in range(cdiv(N, BN)):
        c0 = sn * BN
        c1 = min(c0 + BN, N) - 1
        lo = (max(c0 - WR, 0) // BM) * BM
        hi = min(c1 + WL, N - 1) + 1
        mid_lo = min(max(cdiv(max(c1 - WR, 0), BM) * BM, lo), hi)
        last = min(c0 + WL - BM + 1, N - BM)
        mid_hi = max((last + BM) // BM * BM, mid_lo)
        starts = list(range(lo, mid_lo, BM)) + list(range(mid_lo, mid_hi, BM)) + list(range(mid_hi, hi, BM))
        need = {i // BM * BM for j in range(c0, c1 + 1) for i in range(max(0, j - WR), min(N - 1, j + WL) + 1)}
        bad += starts != list(range(lo, hi, BM)) or not need <= set(starts)
        bad += any(not (s >= c1 - WR and s + BM - 1 <= c0 + WL and s + BM <= N)
                   for s in range(mid_lo, mid_hi, BM))
    return bad


if __name__ == "__main__":
    cases = bad = 0
    for N in NS:
        for BM, BN in [(128, 64), (64, 64), (128, 128), (128, 32), (64, 32), (64, 128), (32, 64)]:
            for WL, WR in WINDOWS + [(1024, 0)]:
                cases += 2
                bad += check_query_side(N, BM, BN, WL, WR) + check_key_side(N, BM, BN, WL, WR)
    print(f"{cases} (N, tile, window) combinations checked: {'all bounds exact' if bad == 0 else f'{bad} FAILURES'}")
    raise SystemExit(1 if bad else 0)
