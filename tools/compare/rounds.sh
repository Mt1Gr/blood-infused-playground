#!/usr/bin/env bash
# Compare frozen clients on one core, reversing order on alternate rounds.
set -euo pipefail
base=$(realpath "$(dirname "$0")/../../.amp/in/orb-backup")
checker="$base/compare/target/release/bloodfft-compare"
pin=(taskset -c "${CPU:-$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')}")
phases=("$@")
launches=${LAUNCHES:-1}
[[ $launches == 1 || $launches == 5 ]] || { echo 'LAUNCHES must be 1 or 5' >&2; exit 2; }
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
    for ((step=0; step<launches*$#; step++)); do
        launch=$((step / $# + 1))
        i=$((step % $#))
        phase=${phases[(round+launch)%2 ? $#-1-i : i]}
        dir="$base/phases/$phase"
        for mode in bench inverse; do
            out="$dir/$mode$round.csv"
            if ((launches > 1)); then out="$dir/$mode$round.$launch.csv"; fi
            # Keep snapshot names out of argv[0] and the inherited environment.
            (
                cd "$dir"
                unset PWD OLDPWD
                if (((round+launch)%2 == 0)); then
                    "${pin[@]}" ./blood-compare "$mode" holdouts > "$mode.tsv"
                    "${pin[@]}" "$checker" "$mode" holdouts < "$mode.tsv" > "$out"
                else
                    "${pin[@]}" "$checker" "$mode" holdouts ./blood-compare > "$out"
                fi
            )
            if ((launch == launches && launches > 1)); then
                python3 -B "$(dirname "$0")/median.py" "$dir/$mode$round" > "$dir/$mode$round.csv"
            fi
        done
        echo "round $round, launch $launch: $phase"
    done
done
for phase in "$@"; do
    current=$(sha256sum < "$base/phases/$phase/blood-compare")
    [[ $current == "${hashes[$phase]}" ]] || { echo "$phase changed during timing" >&2; exit 2; }
done
for phase in "$@"; do
    printf '%s %s\n' "$run" "${hashes[$phase]%% *}" > "$base/phases/$phase/rounds.complete"
done
