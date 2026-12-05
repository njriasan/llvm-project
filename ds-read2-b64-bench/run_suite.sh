#!/bin/bash
# DO NOT MERGE: benchmark support for the ds_read2_b64 gating prototype.
#
# Runs the in-loop (48 points) and straight-line (24 points) microbenchmark
# suites on all visible GPUs, then summarizes.
#   LLVM_BIN=<build of this branch>/bin ./run_suite.sh <outdir>
# Optional: NGPU (default 8), MCPU (default: device target), POLICIES.
set -e
cd "$(dirname "$0")"
OUT=${1:-results-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
NGPU=${NGPU:-8}
POLICIES=${POLICIES:-base,gate,never,ps_gate}
EXTRA=()
[ -n "$MCPU" ] && EXTRA=(--mcpu "$MCPU")
dev=0
run() {
  python3 mb_run.py "$@" "${EXTRA[@]}" --device $dev >> "$OUT/$TAG.jsonl" 2>> "$OUT/$TAG.err" &
  dev=$(( (dev + 1) % NGPU )); if [ $dev -eq 0 ]; then wait; fi
}
TAG=loop
for g in "--pattern direct --sp 16 --d 512 --valu 0 --mfma 8 --n 8" "--pattern direct --sp 16 --d 512 --valu 2 --mfma 8 --n 8" \
         "--pattern direct --sp 16 --d 4096 --valu 0 --mfma 8 --n 8" "--pattern direct --sp 16 --d 512 --valu 8 --mfma 8 --n 8" \
         "--pattern fp6 --sp 512 --n 2 --lanestride 8" "--pattern fp6 --sp 512 --n 4 --lanestride 8" \
         "--pattern cross --d 512 --n 2" "--pattern cross --d 8 --n 4" \
         "--pattern same --sp 512 --d 8 --n 2" "--pattern direct --sp 64 --d 8 --valu 2 --mfma 0 --n 8" \
         "--pattern direct --sp 16 --d 512 --valu 2 --mfma 0 --n 4" "--pattern fp6 --sp 4096 --n 2 --lanestride 8"; do
  run --gen "$g" --policies "$POLICIES" --waves 1,2,4,8 --iters 20000 --rounds 11 --tag loop
done
wait
TAG=noloop
for g in "--pattern direct --sp 64 --d 8 --n 8" "--pattern direct --sp 64 --d 8 --n 4 --valu 4" "--pattern direct --sp 16 --d 512 --n 8 --mfma 8" \
         "--pattern direct --sp 512 --d 4096 --n 8" "--pattern same --sp 512 --d 8 --n 2" "--pattern same --sp 512 --d 8 --n 4" \
         "--pattern cross --d 8 --n 2" "--pattern cross --d 512 --n 4" "--pattern fp6 --sp 512 --n 2 --lanestride 8" \
         "--pattern fp6 --sp 512 --n 4 --lanestride 8" "--pattern fp6 --sp 4096 --n 2 --lanestride 8" "--pattern direct --sp 16 --d 4096 --n 8 --valu 8"; do
  run --gen "$g --noloop" --policies "$POLICIES" --waves 8,32 --iters 1 --rounds 41 --tag noloop
done
wait
python3 summarize.py "$OUT"/loop.jsonl "$OUT"/noloop.jsonl | tee "$OUT/summary.txt"
