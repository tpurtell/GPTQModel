# FITQ encoder bench (#452 encoder duel)

`tests/bench_fitq_encode.py` measures the FITQ split-trellis beam encoder
(`gptqmodel_ext/exllamav3/quant/fitq_pmsplit.cu`, called through
`gptqmodel/exllamav3/modules/quant/exl3_lib/fitq.py`) and checks that its output is bit-identical to the base
kernel at `5583e1768`. `scripts/fitq_encode_bench/run.sh` runs it for any commit on kakapo / cassowary (GB10,
SM121) or maxq (RTX PRO 6000 Max-Q, SM120). The layout the encoder writes is in
[exl3-fitq-layout.md](exl3-fitq-layout.md).

## What is measured

Shapes are GLM-5.3-Flash projections, native `[out, in]` (hidden 4096, `moe_intermediate_size` 2048,
`q_lora_rank` 1536, 64 heads x 256):

| name | shape | code (e2e) | tiles per encoder call | encoder calls per projection |
|---|---|---|---:|---:|
| `exp_gate_up` | 2048 x 4096 | t4 | 128 | 256 |
| `exp_down` | 4096 x 2048 | t4 | 256 | 128 |
| `core_q_a` | 1536 x 4096 | t6 | 96 | 256 |
| `core_q_b` | 16384 x 1536 | t6 | 1024 | 96 |
| `real_e241_gate` | 2048 x 4096 | t4 | 128 | 256 |
| `real_e241_down` | 4096 x 2048 | t4 | 256 | 128 |

Block LDLQ encodes one 16-row block at a time, so each encoder call gets `out / 16` tiles and a projection makes
`in / 16` calls (each call = two beam passes, tail-biting).

- **kernel** cases (`kernel/<shape>/t4|t6/k1024|k2048`, 16 cases): `fitq.encode_tiles(X, code, keep)` on
  `X [out/16, 64, 4]` fp32, CUDA events, 2 warmup + 10 timed calls, median and min ms, tiles/s = tiles / median.
  `X` is approximately N(0, 1) (rotated LDLQ targets in row-scale units).
- **e2e** cases (`e2e/<shape>/t<code>/k1024|k2048`): `gptqmodel.utils.glm5_core.quantize_projection(...,
  codebook="fitq", fitq_keep=keep)` (the quantizer entry the #443 pilot timed; it dispatches to
  `fitq.quantize_fitq`) on the whole projection with a synthetic Hessian, 3 timed runs, wall seconds with
  `cuda.synchronize`. MUL1 (`codebook="mul1"`, same weight, Hessian and bits) is the reference line.
  `kernel share` = calls per projection x kernel median / e2e median.
- **batch** cases (`batch/layer_gate_up|layer_down/t4/k1024|k2048`): one LDLQ step of every routed expert
  projection of one layer in a single encoder call, the launch a batched quantizer would make so the encoder sees
  enough tiles to fill a big GPU (one projection gives only 96-1024 tiles; maxq has 188 SMs). GLM-5.3-Flash has 288
  routed experts per MoE layer: `layer_gate_up` = gate + up of all 288 (576 x 128 = 73,728 tiles), `layer_down` =
  288 down projections (288 x 256 = 73,728 tiles), seeded synthetic tiles. The call is
  `fitq.encode_tiles_batch(X, code, keep, segments=[tiles per projection, ...])` when the measured tree has it,
  otherwise `encode_tiles` looped per projection (the base number is that loop). Reported: seconds per batch
  (3 runs, median / min), tiles/s, `layer est` = batch seconds x LDLQ steps per projection (in/16: 256 for
  gate/up, 128 for down), and MUL1's tile encoder (`quantize.quantize_tiles`, looped per projection) on the same
  tiles. The whole projection cannot be one call: LDLQ feeds each step's quantization error into the next.
- **sweep** (`--sweep`, opt-in, keep 1024): the same layer step split into calls of 1, 8, 16, 32, 64 or 288 experts
  (`sweep/<batch>/t4/k1024/e<E>/<variant>`): seconds per layer step (all chunks), tiles/s and the allocator peak over
  the inputs, for `fitq_loop` (base: `encode_tiles` per projection), `fitq_onecall` (one `encode_tiles` per chunk;
  the base kernel's `bt` scratch is `tiles x 64 x keep x 4` bytes, 18 GiB at 288 experts), `fitq_batch_api`
  (`encode_tiles_batch` per chunk, when present) and `mul1_onecall` (`quantize_tiles` per chunk). Every FITQ
  variant must reproduce the 288-expert batch golden (tiles are independent), so the sweep adds no goldens.
- **real expert**: `real_e241_*` are GLM-5.3-Flash layer 23 routed expert 241 with the exact raw Hessians of the
  #443 pilot (the fixture `real_expert_l23.safetensors`, 134 MB, made by `scripts/fitq_encode_bench/dump_real_expert.py`;
  kept in the duel data directory, not in the repo). Runs only when `--fixture` is given (run.sh passes it
  automatically when the file exists).

Inputs are generated from integer hashing (splitmix64, Irwin-Hall sum of 12 24-bit uniforms, exact in fp64) and
elementwise fp64 Hessian construction, so they are bit-identical on every host and Python / NumPy build.

## Exactness

Every case hashes its output with xxh3-128: the encoded states (kernel cases) or every packed tensor of the
projection (`trellis`, `suh`, `svh`, `fitq`, `fitq_srow`; e2e cases), plus the input. `scripts/fitq_encode_bench/golden.json`
holds the base kernel's hashes per GPU arch (`sm121`, `sm120`), produced by `run.sh --sha 5583e1768 --write-golden`
on cassowary and maxq with the pinned venv. Per case `exact` is:

- `yes`: output hash equals the base golden for this arch;
- `FAIL`: it differs (hard fail, exit code 3); `FAIL-input`: the input hash differs from the golden (bench or
  environment drift, not the kernel); `FAIL-tailbiting`; `FAIL-nondeterministic`: the e2e repeats disagree;
- `no-golden`: no golden for this arch / case.

The e2e hashes depend on cuBLAS / the GPU arch (the LDLQ feedback matmuls), which is why goldens are per arch and
the venv is pinned; the kernel-case hashes are also compared across archs (`cross_arch_equal` in the JSON).

## Running it

From any checkout at the bench commit (the bench and golden are always the organizer's, never the entrant's):

    scripts/fitq_encode_bench/run.sh --host cassowary --sha <entrant commit> --repo <entrant worktree> --label <name>
    scripts/fitq_encode_bench/run.sh --host maxq      --sha <entrant commit> --repo <entrant worktree> --label <name>

`run.sh` stages `git archive <sha>` (gptqmodel, gptqmodel_ext; uncommitted changes are never measured) under
`~/Developer/cute-worktrees/claude-fitq-enc-bench` on the host, creates the pinned venv
(`requirements.lock`, Python 3.14t, torch 2.15.0+cu132) if missing, JIT-builds the extension without the GPU lock
(about 1 minute; `maxq-build` lock on maxq), runs the bench under
`peerswarm resource exec --locks <host>` (`--exclusive` on the Sparks) and copies `results.json` and
`results.md` back to `--out` (default `peerswarm.state/work/data/2026/12/08/fitq-enc-duel-452/runs/<label>-<host>`).
Speedups are against `fitq-enc-duel-452/baseline/<host>/results.json` (kakapo and cassowary share one GB10
baseline; `--baseline none` to skip). Before queueing for the GPU lock, and again at the grant, run.sh waits
(up to `FITQ_CALM_MAX`, default 1800 s) for CPU PSI some avg10 <= 10 and memory <= 5 on the host (`host.sh calm`):
the encoder loop syncs the host once per call, so CPU load from gates inflates FITQ times several-fold; every
result records PSI in `gpu_samples`. run.sh executes from a private copy of itself, so editing the checkout never
disturbs a run in flight.
Bench arguments go after `--`, e.g. `-- --quick --cases exp_down` (`--quick`: 3 kernel reps, 1 e2e rep;
`--cases`: comma-separated substrings of case ids; `--skip-e2e`, `--skip-kernel`). Wrap it in
`peerswarm job run` for a durable run. A full run is about 10 to 15 minutes on GB10.

On a host with the venv and a built tree, the bench also runs directly:

    PYTHONPATH=<tree> python tests/bench_fitq_encode.py --src <tree> --out <dir> [--fixture <file>] [--quick]

## Contract for entrants

Keep `fitq.encode_tiles(X, code, keep)` and `glm5_core.quantize_projection(..., codebook="fitq", fitq_keep=keep)`
callable as at `5583e1768`. Optionally implement
`fitq.encode_tiles_batch(X, code, keep, *, segments)` (reference loop in `fitq.py` on `work/claude/fitq-enc-bench`,
e4645c8c5; segments = tile count per projection, summing to `X.shape[0]`); its output must equal `torch.cat` of
`encode_tiles` over the segments. Everything below them (kernel, launcher, binding, the two-pass glue) may change. The
encoded states must stay bit-identical at the same keep.
