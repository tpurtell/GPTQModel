#!/usr/bin/env bash
# Host side of the FITQ encoder bench (docs/fitq-encode-bench.md). Runs ON the GPU host (kakapo, cassowary,
# maxq), from the staged run directory that run.sh rsyncs there:
#
#   <stage>/src/<sha>/      the entrant tree at exactly <sha> (git archive: gptqmodel, gptqmodel_ext)
#   <stage>/bench/          the organizer's bench (tests/bench_fitq_encode.py, golden, fixtures, this script)
#   <stage>/build/          per-host JIT build cache (GPTQMODEL_EXLLAMAV3_BUILD_ROOT; content-fingerprinted)
#   <stage>/.venv           pinned host venv (scripts/fitq_encode_bench/requirements.lock, Python 3.14t, cu132)
#
#   host.sh venv                      create the pinned venv if missing (CPU only, no lock)
#   host.sh build <sha>               JIT-build the extension of src/<sha> for this host's GPU arch (no lock)
#   host.sh bench <sha> <out> [args]  run the bench (hold the host GPU lock around this step only)
#   host.sh calm                      exit 0 if CPU / memory pressure allow a timed run
set -euo pipefail
stage=$(cd "$(dirname "$0")/.." && pwd)
cmd=$1; shift
venv=$stage/.venv
py=$venv/bin/python
export PATH=$venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export GPTQMODEL_EXLLAMAV3_BUILD_ROOT=$stage/build TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

arch() {
  case "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')" in
    12.1) echo 12.1 ;; 12.0) echo 12.0 ;; *) nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 ;;
  esac
}

case "$cmd" in
  venv)
    if [ -x "$py" ] && "$py" -c 'import torch, xxhash, safetensors' 2>/dev/null; then
      echo "venv ok: $("$py" -c 'import torch; print(torch.__version__)')"; exit 0
    fi
    [ -x "$py" ] || uv venv -q -p 3.14t "$venv"
    nice -n 19 uv pip install -q -p "$py" -r "$stage/bench/requirements.lock" \
      --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
    "$py" -c 'import torch; print("venv ok:", torch.__version__, torch.version.cuda)'
    ;;
  build)
    sha=$1
    export TORCH_CUDA_ARCH_LIST=$(arch) MAX_JOBS=${MAX_JOBS:-12}
    cd "$stage/src/$sha"
    t0=$(date +%s)
    PYTHONPATH=$stage/src/$sha nice -n 10 "$py" "$stage/bench/bench_fitq_encode.py" --build-only --out /tmp \
      2> >(grep -v -E "nanobind|leaked|skipped remainder|refleaks|_pytree|frozen" >&2)
    echo "build seconds: $(( $(date +%s) - t0 ))"
    ;;
  bench)
    sha=$1; out=$2; shift 2
    export TORCH_CUDA_ARCH_LIST=$(arch)
    mkdir -p "$out"
    cd "$stage/src/$sha"
    PYTHONPATH=$stage/src/$sha "$py" "$stage/bench/bench_fitq_encode.py" --sha "$sha" --out "$out" \
      --golden "$stage/bench/golden.json" "$@" \
      2> >(grep -v -E "nanobind|leaked|skipped remainder|refleaks|_pytree|frozen" >&2)
    ;;
  calm)  # exit 0 when CPU PSI some avg10 <= 10 and memory PSI some avg10 <= 5 (AGENTS.md grant check)
    awk -v c=10 -v m=5 'FNR == 1 { split($2, a, "="); lim = (FILENAME ~ /cpu/) ? c : m; if (a[2] + 0 > lim) bad = 1 }
      END { exit bad }' /proc/pressure/cpu /proc/pressure/memory
    ;;
  *) echo "usage: host.sh venv | build <sha> | bench <sha> <out> [bench args] | calm" >&2; exit 2 ;;
esac
