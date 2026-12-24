#!/usr/bin/env bash
# FINAL: regenerate every kernel/e2e number in the paper on ONE host with the final kernel.
# Usage: bash run_final.sh   (~1.5-2 h on one A100). Output: results_*.csv + run_final.log,
# consumed by bench/make_tables.py. (The attention-decay fit is model-only and stays in v3/.)
set -uo pipefail
exec > >(tee run_final.log) 2>&1
export UV_NO_CACHE=1

ENV=${SWFA_ENV:-/workspace/fa}  # where to create the Python environment
if [ ! -x "$ENV/bin/python" ]; then
  uv venv "$ENV" --python 3.12
  uv pip install --python "$ENV/bin/python" torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$ENV/bin/python" numpy packaging
  WHEEL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3
  uv pip install --python "$ENV/bin/python" \
    "$WHEEL/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
fi
PY="$ENV/bin/python"
B="$PY bench_window_attention.py --swfa swfa_triton:swfa_forward --repeats 3"

"$PY" -c "import torch, triton, flash_attn; print(torch.cuda.get_device_name(), torch.__version__, triton.__version__, flash_attn.__version__)"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit,driver_version --format=csv

echo "== correctness: FP16, BF16, GQA (forward + backward) =="
"$PY" swfa_triton.py || { echo "SELF-TEST FAILED -- stopping"; exit 1; }

run() {  # run <name> <args...>: forward and forward+backward
  local name=$1; shift
  echo "== $name =="
  $B "$@" --csv "results_${name}_fwd.csv"
  $B "$@" --backward --csv "results_${name}_bwd.csv"
}

run sym512                                                  # main tables, symmetric w=512, d=128, FP16
for W in 256 1024 4096; do
  run causal$W --causal --window $W --seqlens 4096 8192 16384 32768
done
run d64 --causal --window 1024 --headdim 64 --heads 32
run mistral --heads 32 --kv-heads 8 --causal --window 4096 --dtype bf16 \
    --seqlens 8192 16384 32768 --ref-max-n 4096 --sdpa-max-n 8192
run bf16_sym512 --dtype bf16

for D in fp16 bf16; do
  echo "== end-to-end GPT training, causal 512, $D =="
  "$PY" bench_e2e.py --dtype $D --seqlens 4096 8192 16384 --window 512 \
    --impls fa2-dense fa2-window swfa --csv results_e2e_$D.csv
done

echo "DONE"
