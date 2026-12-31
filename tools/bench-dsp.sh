#!/usr/bin/env bash
# Offline interleaved A-B-B-A DSP benchmark runner for Bubbleton (48 kHz / 256 frames).
#
# Single-tree baseline:
#   tools/bench-dsp.sh [--cpu CORE] [--blocks N] [--runs R] [--device NAME]
#
# Interleaved ABBA comparison between two compiled bench_dsp binaries:
#   tools/bench-dsp.sh --compare BASE_BIN HEAD_BIN [--cpu CORE] [--blocks N] [--rounds K] [--device NAME]
set -euo pipefail
cd "$(dirname "$0")/.."

CPU=""
BLOCKS=2000
RUNS=7
ROUNDS=3
DEVICE=""
BASE_BIN=""
HEAD_BIN=""

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) CPU=$2; shift 2 ;;
    --blocks) BLOCKS=$2; shift 2 ;;
    --runs) RUNS=$2; shift 2 ;;
    --rounds) ROUNDS=$2; shift 2 ;;
    --device) DEVICE=$2; shift 2 ;;
    --compare) BASE_BIN=$2; HEAD_BIN=$3; shift 3 ;;
    *) echo "usage: tools/bench-dsp.sh [--compare BASE_BIN HEAD_BIN] [--cpu CORE] [--blocks N] [--runs R] [--rounds K] [--device NAME]" >&2; exit 2 ;;
  esac
done

run_pinned() {
  if [ -n "$CPU" ] && command -v taskset >/dev/null 2>&1; then
    taskset -c "$CPU" "$@"
  else
    "$@"
  fi
}

extra_args=(--blocks "$BLOCKS" --runs "$RUNS")
if [ -n "$DEVICE" ]; then
  extra_args+=(--device "$DEVICE")
fi

if [ -z "$BASE_BIN" ]; then
  if [[ -z ${CARGO_TARGET_DIR:-} && -f .git ]]; then
    export CARGO_TARGET_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/bubbleton-target/$(basename "$PWD")"
  fi
  if ! command -v cargo >/dev/null && command -v nix >/dev/null; then
    exec tools/nix-shell.sh "$PWD/tools/bench-dsp.sh" \
      ${CPU:+--cpu "$CPU"} --blocks "$BLOCKS" --runs "$RUNS" ${DEVICE:+--device "$DEVICE"}
  fi
  cargo build --release --locked --example bench_dsp
  bin="${CARGO_TARGET_DIR:-$PWD/target}/release/examples/bench_dsp"
  run_pinned "$bin" "${extra_args[@]}"
  exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Interleaved A-B-B-A order cancels thermal drift and background load trends.
for r in $(seq 1 "$ROUNDS"); do
  run_pinned "$BASE_BIN" --blocks "$BLOCKS" --runs 1 ${DEVICE:+--device "$DEVICE"} >> "$tmp/a.tsv"
  run_pinned "$HEAD_BIN" --blocks "$BLOCKS" --runs 1 ${DEVICE:+--device "$DEVICE"} >> "$tmp/b.tsv"
  run_pinned "$HEAD_BIN" --blocks "$BLOCKS" --runs 1 ${DEVICE:+--device "$DEVICE"} >> "$tmp/b.tsv"
  run_pinned "$BASE_BIN" --blocks "$BLOCKS" --runs 1 ${DEVICE:+--device "$DEVICE"} >> "$tmp/a.tsv"
done

python3 - "$tmp/a.tsv" "$tmp/b.tsv" <<'PY'
import sys, statistics
from collections import defaultdict

def load(path):
    vals = defaultdict(list)
    p99s = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.startswith("device\t") or not line.strip():
                continue
            dev, med, p99, *_ = line.strip().split("\t")
            vals[dev].append(float(med))
            p99s[dev].append(float(p99))
    return vals, p99s

a_vals, a_p99 = load(sys.argv[1])
b_vals, b_p99 = load(sys.argv[2])

print(f"{'Device':16s} {'Base us':>9s} {'Head us':>9s} {'Delta':>8s} {'Head %5.3ms':>11s} {'Noise':>9s}")
print("-" * 68)
noisy = False
for dev in a_vals:
    am = statistics.median(a_vals[dev])
    bm = statistics.median(b_vals[dev])
    delta = ((bm - am) / am * 100.0) if am > 0 else 0.0
    a_sp = (max(a_vals[dev]) - min(a_vals[dev])) / am * 100.0 if am > 0 else 0.0
    b_sp = (max(b_vals[dev]) - min(b_vals[dev])) / bm * 100.0 if bm > 0 else 0.0
    spread = max(a_sp, b_sp)
    flag = " NOISY" if spread > 5.0 else ""
    if spread > 5.0:
        noisy = True
    pct = bm / 5333.333 * 100.0
    print(f"{dev:16s} {am:9.3f} {bm:9.3f} {delta:+7.2f}% {pct:10.3f}% {spread:7.1f}%{flag}")
if noisy:
    print("\nWarning: spread > 5% detected on one or more devices; rerun pinned on an idle core.", file=sys.stderr)
PY
