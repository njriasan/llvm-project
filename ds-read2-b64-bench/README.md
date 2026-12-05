# ds_read2_b64 microbenchmarks — DO NOT MERGE

> **Drop the commits for this directory before upstreaming.** It exists so the
> measurements behind the `slow-ds-read2-b64` gate can be repeated on other
> targets (gfx942, gfx1250) and is not meant to land in LLVM.

Two independent benchmarks:

| | What it measures | Needs |
|---|---|---|
| `hw.hip` | Hardware cost of the issued instruction: `ds_read2_b64` / `ds_read2st64_b64` vs two `ds_read_b64` (and `ds_read_b128`), all via inline asm, so the compiler can't change the forms. Throughput at 1–8 waves/SIMD, dependent latency, offset/stride sweep, VALU mix. | a HIP compiler for the target, a GPU |
| `run_suite.sh` (`gen_ir.py` + `mb_run.py`) | Compiler policies on generated LLVM IR loops: upstream pairing vs this patch's gate vs never pairing, plus an emulated post-RA split. 12 loop configs × 1/2/4/8 workgroups per CU (48 points) and 12 straight-line configs × 8/32 (24 points). | `llc`, `llvm-mc`, `ld.lld` from **this branch**; ROCm runtime (`libamdhip64.so`); a GPU |

Whether the feature should be enabled on a target is decided by `hw.hip`; the IR
suite then checks that the gate's register-pressure guards behave on that
target's scheduler and register file.

## Running

```sh
# Build this branch (llc, llvm-mc, ld.lld; add clang for gfx1250 hw.hip).
cmake -G Ninja -S llvm -B build -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_TARGETS_TO_BUILD="AMDGPU;X86" -DLLVM_ENABLE_PROJECTS="lld;clang"
ninja -C build llc llvm-mc lld clang

cd ds-read2-b64-bench
export LD_LIBRARY_PATH=/opt/rocm/lib LLVM_BIN=$PWD/../build/bin

# IR suite (all visible GPUs; NGPU=1 to use one). The target is taken from the
# device; MCPU=gfx942 overrides it.
./run_suite.sh results-$(hostname)          # writes loop.jsonl, noloop.jsonl, summary.txt

# Hardware characterization.
#   gfx942 / gfx950: ROCm's clang works.
/opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx942 -O3 -std=c++17 hw.hip -o hw
#   gfx1250: needs a clang that knows gfx1250 (e.g. this branch's) and ROCm
#   device libraries that include gfx1250.
$LLVM_BIN/clang++ -x hip --rocm-path=/opt/rocm --offload-arch=gfx1250 -O3 -std=c++17 hw.hip -o hw
HIP_VISIBLE_DEVICES=0 ./hw all > hw.txt     # or one of: lat deep valu offs burst rep4
```

`mb_run.py --compile-only --mcpu <gfx> --gen "<gen_ir args>"` prints the loop's
instruction counts per policy without a GPU, which is useful to check that a
config still exercises the gate on a new target.

## Policies (`mb_run.py`)

| Policy | llc flags | Meaning |
|---|---|---|
| `base` | `-mattr=-slow-ds-read2-b64` | upstream behavior: pair every candidate |
| `gate` | `-mattr=+slow-ds-read2-b64` | this patch (default on gfx950; forced on for other targets) |
| `never` | `gate` + `-amdgpu-ds-read2-b64-keep-pressure-pct=0 -amdgpu-ds-read2-b64-keep-occupancy-margin=0` | never form `ds_read2_b64` |
| `ps_<p>` | policy `<p>`, then `postsplit.py` on the final asm | emulates a post-RA pass splitting every remaining pair (not part of the patch; measures what such a pass would add) |

Ratios are against the first policy. Metric: per-wave cycle-counter ratio at
≤ 2 workgroups/CU (wall time is launch-dominated there), wall time otherwise;
straight-line points always use wall time. Loop heads are 64-byte aligned
(`--no-align-loops` to disable): at 1–2 waves/SIMD gfx950 otherwise shows ±20%
instruction-fetch artifacts unrelated to the loads.

## Porting notes (gfx942, gfx1250)

- `hw.hip` selects mnemonics and waits per target (`ds_load_2addr_b64`,
  `s_wait_dscnt` on gfx12), uses the wavefront size for lane/wave indexing, and
  reads time with `__builtin_readcyclecounter()` (`s_memtime` on gfx9,
  `s_get_shader_cycles_u64` on gfx1250). Compiled and checked on gfx942, gfx950
  and gfx1250 (device code; gfx1250 not run, no hardware).
- `gen_ir.py --arch` picks the matrix op: gfx950 uses the original bf16
  16x16x32 and scaled f8f6f4 MFMAs. gfx942 uses bf16 16x16x16 (1k) for the
  MFMA-only work in `direct`. gfx1250 (wave32) uses WMMA f32 16x16x32 bf16.
  Where no instruction takes the 16/24-byte loaded operand (gfx942/gfx1250
  `same`, `cross`, `fp6`), an inline-asm "tuple consumer" takes the operand in
  one register tuple and ties the accumulator, preserving the tuple
  constraints that make pairing copy-free or not. `--consumer asm` forces this
  on gfx950 too, for comparison.
- "waves" in both tools are workgroups of 256 threads per CU: one wave per SIMD
  for wave64 on 4 SIMDs, two per SIMD for wave32.
- The occupancy-revert configs (`direct ... --mfma 8 --n 8`) depend on the
  register file and the scheduler; on a new target check with
  `--compile-only` whether `never` changes VGPRs/occupancy relative to `base`
  the way it does on gfx950 (64 → 54 VGPRs at the 8-wave step).

## gfx950 reference results (MI355X, this branch)

Raw data in `results-gfx950/` (`hw.txt`, `loop.jsonl`, `noloop.jsonl`, `summary.txt`).

This historical run predates the harness fixes. The deep-throughput setup
initialized 32 KiB with only 16 KiB allocated, `rep4` allowed the compiler to
move result uses before the LDS wait, and the IR overstated FP6 load alignment
and used an execution-only barrier after LDS initialization.

**Hardware (`hw.hip`).** Cycle-counter ticks (`s_memtime`).

| | 2× `ds_read_b64` | `ds_read2_b64` | `ds_read2st64_b64` | `ds_read_b128` |
|---|---|---|---|---|
| dependent latency (1 wave) | 104.0 | 116.0 | 116.0 | 164.0 |
| throughput, ticks/pair/wave, 1 wave(s)/SIMD | 41.26 | 45.43 | 45.39 | 37.01 |
| throughput, ticks/pair/wave, 4 wave(s)/SIMD | 58.87 | 102.17 | 102.14 | 58.91 |
| throughput, ticks/pair/wave, 8 wave(s)/SIMD | 70.87 | 113.10 | 113.39 | 60.10 |

The offset sweep (`offs`) gives the same ratio for every offset from 8 B to 2040 B (st64 up to 4 KiB).
In hardware counters this is 8 `SQ_LDS_IDX_ACTIVE` cycles per wave for the pair vs 2 + 2 for two b64 loads.

**In-loop suite (48 points)**, vs `base`:

| Policy | Geomean | Points worse than +5% | Worst | Best |
|---|---|---|---|---|
| `gate` | -8.3% | 0 | +2.5% | -40.3% |
| `never` | -5.4% | 8 | +43.9% | -38.9% |
| `ps_gate` | -11.9% | 0 | +2.5% | -40.2% |

**Straight-line suite (24 points)**, vs `base`:

| Policy | Geomean | Points worse than +5% | Worst | Best |
|---|---|---|---|---|
| `gate` | -2.2% | 0 | +0.5% | -6.5% |
| `never` | -3.0% | 0 | +0.0% | -9.7% |
| `ps_gate` | -2.6% | 0 | -0.6% | -6.0% |

In-loop points where the gate keeps the pairs (`gate` ≈ 0%) are the 4
`direct ... --mfma 8 --n 8` configs (never pairing triggers the scheduler's
occupancy revert: +19..+44% at 1–2 waves/SIMD) plus `cross --d 8 --n 4` and
`fp6 --n 4`; there `ps_gate` shows what a post-RA split would add (−3..−15%).

## gfx942 results (MI300X)

`results-gfx942/` contains the raw hardware timings, LDS counters, IR suite
measurements, and corpus replay samples. The IR suite includes corrected FP6
runs with the alignment derived from the LDS base, lane stride, and operand
spacing. Workgroup fences around the initialization barrier ensure the timed
reads observe the initialized LDS data.

Both `ds_read2_b64` and `ds_read2st64_b64` take 116 ticks in the dependency
chain, the same as two `ds_read_b64` with `lgkmcnt(0)`. At lane stride 8,
the offset sweep measures 64 ticks per pair per wave for both forms. At
launch densities of 1, 2, and 4 workgroups per CU, the 512-byte-offset
throughput test measures 8.002 `SQ_LDS_IDX_ACTIVE` cycles per pair per wave
for all three variants, including the common LDS initialization overhead.
`SQ_LDS_BANK_CONFLICT` is zero in those dispatches. The 8-workgroup counter
samples include outliers and are retained in the CSV.

In `hw.txt`, `w` is the launch density. On gfx942, the LDS allocations cap
residency at four workgroups per CU in `deep` and two in `offs`. The `deep`
`B/tick/CU` field uses per-wave elapsed ticks and overstates aggregate
throughput when the launched workgroups execute in multiple batches.

| IR policy vs `base` | In-loop geomean (48 points) | In-loop points slower by >5% | Worst in-loop | Straight-line geomean (24 points) |
|---|---:|---:|---:|---:|
| `gate` | −0.7% | 1 | +7.8% | +0.4% |
| `never` | +6.5% | 15 | +66.9% | +0.1% |
| `ps_gate` | +0.9% | 4 | +12.2% | +0.2% |

The default gfx942 compiler output is byte-identical to baseline for all 13
public corpus cases. Forcing the gate changes three `mm` kernels. All captured
outputs match. The table compares medians over seven interleaved rounds,
including a second run of the same baseline object as a control.
[Corpus snapshot](https://github.com/facebookexperimental/llvm_gpu_backend_benchmarks/tree/78b7cb1732a6976a5fb5de4cb26f34635354d166/fbexperimental_triton_tlx_ops/gfx942)

| `mm` shape (M × N × K) | Baseline (µs) | Second baseline (µs) | Forced gate (µs) | Forced gate vs baseline |
|---|---:|---:|---:|---:|
| 128 × 1536 × 3072 | 9.40 | 9.42 | 9.34 | −0.6% |
| 2032 × 18688 × 512 | 99.83 | 100.77 | 101.55 | +1.7% |
| 2032 × 2560 × 18688 | 452.85 | 454.09 | 463.11 | +2.3% |

`slow-ds-read2-b64` stays disabled by default on gfx942.
