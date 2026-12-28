#!/usr/bin/env bash
# Compare frozen clients on one core, reversing order on alternate rounds.
set -euo pipefail
base=$(realpath "$(dirname "$0")/../../.amp/in/orb-backup")
checker="$base/compare/target/release/bloodfft-compare"
pin=(taskset -c "${CPU:-$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')}")
phases=("$@")
(( $# )) || { echo 'usage: rounds.sh paired0 [candidate ...]' >&2; exit 2; }
# Concurrent writers could otherwise mix CSVs even with distinct run IDs.
exec 9<"$base/phases"
flock -n 9 || { echo 'Another benchmark run is active' >&2; exit 2; }
run=$(cat /proc/sys/kernel/random/uuid)
declare -A hashes
for phase in "$@"; do
    [[ $phase =~ ^[a-zA-Z0-9_-]+$ && -x $base/phases/$phase/blood-compare ]] || exit 2
    grep -q '^PASS: .* scalar cases, .* SIMD cases,' "$base/phases/$phase/check.txt" || exit 2
    hashes[$phase]=$(sha256sum < "$base/phases/$phase/blood-compare")
done
# A rerun replaces files one at a time. Never score a partially replaced set.
for phase in "$@"; do rm -f "$base/phases/$phase/rounds.complete"; done
for round in {1..5}; do
    for ((i=0; i<$#; i++)); do
        phase=${phases[round%2 ? i : $#-1-i]}
        dir="$base/phases/$phase"
        for mode in bench inverse; do
            if ((round%2)); then
                "${pin[@]}" "$dir/blood-compare" "$mode" holdouts > "$dir/$mode.tsv"
                "${pin[@]}" "$checker" "$mode" holdouts < "$dir/$mode.tsv" > "$dir/$mode$round.csv"
            else
                "${pin[@]}" "$checker" "$mode" holdouts "$dir/blood-compare" > "$dir/$mode$round.csv"
            fi
        done
        echo "round $round: $phase"
    done
done
for phase in "$@"; do
    current=$(sha256sum < "$base/phases/$phase/blood-compare")
    [[ $current == "${hashes[$phase]}" ]] || { echo "$phase changed during timing" >&2; exit 2; }
done
for phase in "$@"; do
    printf '%s %s\n' "$run" "${hashes[$phase]%% *}" > "$base/phases/$phase/rounds.complete"
done
