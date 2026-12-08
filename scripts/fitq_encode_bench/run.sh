#!/usr/bin/env bash
# Organizer runner of the FITQ encoder bench (#452), run from raptor. See docs/fitq-encode-bench.md.
#
#   scripts/fitq_encode_bench/run.sh --host kakapo|cassowary|maxq --sha <commit> [--repo <checkout>]
#       [--label <name>] [--out <local dir>] [--baseline <results.json>|none] [--fixture <file>|none]
#       [--write-golden] [--no-lock] [-- <bench args, e.g. --quick --cases exp_down>]
#
# 1. stages the bench (this checkout's tests/bench_fitq_encode.py, golden.json, host.sh, requirements.lock)
#    and `git archive <sha>` of the entrant tree (gptqmodel, gptqmodel_ext) under
#    ~/Developer/cute-worktrees/claude-fitq-enc-bench on the host; src/<sha12> is immutable once staged;
# 2. creates the pinned venv if missing and JIT-builds the extension for that tree (no GPU lock; maxq-build on
#    maxq);
# 3. runs the bench under `peerswarm resource exec --locks <host>` (--exclusive on the 3-slot Sparks);
# 4. copies results.json / results.md (and golden.json with --write-golden) back to --out.
set -euo pipefail
# Run from a private copy, so editing or checking out this file never changes a run in flight.
if [ -z "${FITQ_BENCH_HERE:-}" ]; then
  FITQ_BENCH_HERE=$(cd "$(dirname "$0")" && pwd)
  copy=$(mktemp "${TMPDIR:-/tmp}/fitq-bench-run.XXXXXX.sh")
  cp "$0" "$copy"
  FITQ_BENCH_HERE=$FITQ_BENCH_HERE exec bash "$copy" "$@"
fi
here=$FITQ_BENCH_HERE
tool=$(cd "$here/../.." && pwd)
PS=${PEERSWARM:-/home/tj/Developer/cuteafd/peerswarm/target/release/peerswarm}
PS_ROOT=${PEERSWARM_ROOT:-/home/tj/Developer/cuteafd}
DUEL=${FITQ_DUEL_DIR:-/home/tj/Developer/cuteafd/peerswarm.state/work/data/2026/12/08/fitq-enc-duel-452}
stage_rel=Developer/cute-worktrees/claude-fitq-enc-bench

host= sha= repo=$tool label= out= baseline=auto fixture=auto write_golden= lock=1
while [ $# -gt 0 ]; do
  case "$1" in
    --host) host=$2; shift 2 ;;
    --sha) sha=$2; shift 2 ;;
    --repo) repo=$2; shift 2 ;;
    --label) label=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --baseline) baseline=$2; shift 2 ;;
    --fixture) fixture=$2; shift 2 ;;
    --write-golden) write_golden=1; shift ;;
    --no-lock) lock=; shift ;;
    --) shift; break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$host" ] && [ -n "$sha" ] || { sed -n 2,16p "$0"; exit 2; }
case "$host" in kakapo|cassowary) locks=(--locks "$host" --exclusive); build_locks=() ;;
  maxq) locks=(--locks maxq); build_locks=(--locks maxq-build) ;;
  *) echo "host must be kakapo, cassowary or maxq (raptor GPUs are not used)" >&2; exit 2 ;; esac

full=$(git -C "$repo" rev-parse --verify "$sha^{commit}")
short=${full:0:12}
label=${label:-$short}
out=${out:-$DUEL/runs/$label-$host}
mkdir -p "$out"
if [ "$baseline" = auto ]; then  # kakapo and cassowary are the same GB10 build: either baseline serves both
  baseline=$DUEL/baseline/$host/results.json
  for h in cassowary kakapo; do [ -f "$baseline" ] || baseline=$DUEL/baseline/$h/results.json; done
  case "$host" in maxq) baseline=$DUEL/baseline/maxq/results.json ;; esac
fi
[ "$fixture" = auto ] && fixture=$DUEL/fixtures/real_expert_l23.safetensors
log() { echo "[run $(date +%H:%M:%S)] $*"; }

log "host=$host sha=$full label=$label out=$out tool=$(git -C "$tool" rev-parse --short=12 HEAD)"
ssh "$host" "mkdir -p $stage_rel/bench $stage_rel/src $stage_rel/out $stage_rel/build $stage_rel/fixtures"
rsync -a "$tool/tests/bench_fitq_encode.py" "$here/host.sh" "$here/requirements.lock" "$here/golden.json" \
  "$host:$stage_rel/bench/"
if ! ssh "$host" "test -f $stage_rel/src/$short/.staged"; then
  log "staging $short"
  ssh "$host" "mkdir -p $stage_rel/src/$short"
  git -C "$repo" archive --format=tar "$full" gptqmodel gptqmodel_ext | ssh "$host" "tar -x -C $stage_rel/src/$short"
  ssh "$host" "echo $full > $stage_rel/src/$short/.staged"
fi
bench_args=(--label "$label" --tool "$(git -C "$tool" rev-parse --short=12 HEAD)$(git -C "$tool" diff --quiet HEAD -- tests/bench_fitq_encode.py scripts/fitq_encode_bench || echo -dirty)")
if [ "$baseline" != none ] && [ -f "$baseline" ]; then
  rsync -a "$baseline" "$host:$stage_rel/out/baseline-$host.json"
  bench_args+=(--baseline "\$HOME/$stage_rel/out/baseline-$host.json")
  log "baseline $baseline"
fi
if [ "$fixture" != none ] && [ -f "$fixture" ]; then
  rsync -a "$fixture" "$host:$stage_rel/fixtures/"
  bench_args+=(--fixture "\$HOME/$stage_rel/fixtures/$(basename "$fixture")")
  log "fixture $fixture"
fi
[ -n "$write_golden" ] && bench_args+=(--write-golden)

log "venv + build (no GPU lock)"
ssh "$host" "bash $stage_rel/bench/host.sh venv"
if ssh "$host" "test -f $stage_rel/src/$short/.built"; then
  log "extension of $short already built on $host (src is immutable): no build step"
elif [ ${#build_locks[@]} -gt 0 ]; then
  "$PS" --root "$PS_ROOT" resource exec "${build_locks[@]}" --nice 19 --task fitq-enc-452-build --sha "$full" -- \
    ssh "$host" "MAX_JOBS=8 bash $stage_rel/bench/host.sh build $short"
else
  ssh "$host" "bash $stage_rel/bench/host.sh build $short"
fi
ssh "$host" "touch $stage_rel/src/$short/.built"

remote_out=\$HOME/$stage_rel/out/$label-$host
cmd="bash $stage_rel/bench/host.sh bench $short $remote_out ${bench_args[*]} $*"
log "bench: $cmd"
# Pressure-only grant check (AGENTS.md: CPU PSI avg10 <= 10, memory <= 5): the encoder loop syncs the host once
# per call, so a loaded host (cpu-gates on maxq) inflates FITQ times several-fold. Wait for a calm host before
# queueing and re-check at grant; after FITQ_CALM_MAX seconds run anyway, the results record the PSI samples.
psi_ok="bash $stage_rel/bench/host.sh calm"
calm_wait() {
  local t0=$(date +%s)
  until ssh "$host" "$psi_ok"; do
    if [ $(( $(date +%s) - t0 )) -ge "${FITQ_CALM_MAX:-1800}" ]; then
      log "host still under pressure after ${FITQ_CALM_MAX:-1800}s: running anyway (see psi in results)"; return 0
    fi
    sleep 30
  done
  log "host pressure ok: $(ssh "$host" "head -1 /proc/pressure/cpu")"
}
rc=0
if [ -n "$lock" ]; then
  for attempt in 1 2 3; do
    calm_wait
    rc=0
    pre=()
    [ "$attempt" -lt 3 ] && pre=(--preflight "ssh $host $psi_ok" --preflight-at-grant)
    "$PS" --root "$PS_ROOT" resource exec "${locks[@]}" "${pre[@]}" --max-run 5400 --task fitq-enc-452 \
      --sha "$full" -- ssh "$host" "$cmd" || rc=$?
    [ "$rc" -eq 78 ] || break
    log "pressure rose before the grant (attempt $attempt): waiting again"
  done
else
  ssh "$host" "$cmd" || rc=$?
fi
rsync -a "$host:$stage_rel/out/$label-$host/" "$out/" || true
[ -n "$write_golden" ] && rsync -a "$host:$stage_rel/bench/golden.json" "$out/golden.json"
log "rc=$rc results: $out/results.md"
[ -f "$out/results.md" ] && cat "$out/results.md"
exit $rc
