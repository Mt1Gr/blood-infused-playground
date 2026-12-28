#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && $1 =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'usage: run.sh PHASE' >&2; exit 2; }
here=$(realpath "$(dirname "$0")")
phase="$here/../../../.amp/in/orb-backup/phases/$1"
test -s "$phase/src/package.blood"
work=$(mktemp -d "$phase/build.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work"/{bloodfft,client}
cp "$phase"/src/*.blood "$work/bloodfft/"
pin=$(sed -n '/toolchain:/p' "$phase/src/package.blood")
printf 'Workspace { members: ["bloodfft", "client"]\n%s\n}\n' "$pin" > "$work/workspace.blood"
echo 'Package { name: "comparison", entry: "comparison.main", deps: [Dep { name: "bloodfft" }] }' > "$work/client/package.blood"
sed '/^[[:space:]]*toolchain:/d' "$phase/src/package.blood" > "$work/bloodfft/package.blood"
cd "$work"
export BLOOD_JOBS=1 TMPDIR="$work"
if [[ $1 == paired0 ]]; then
    case $(uname -m) in
        x86_64) planner=FftPlannerAvx ;;
        aarch64) planner=FftPlannerNeon ;;
        *) echo 'No matching SIMD planner on this architecture' >&2; exit 1 ;;
    esac
    if ! command -v cargo >/dev/null && [[ -f "$HOME/.cargo/env" ]]; then source "$HOME/.cargo/env"; fi
    cp "$here"/../Cargo.{toml,lock} .
    mkdir -p src/bin
    sed "s/PLANNER/$planner/g; s/REQUIRE/.expect(\"$planner unavailable\")/" "$here/rust.rs.in" > src/bin/simd.rs
    sed 's/PLANNER/FftPlannerScalar/g; s/REQUIRE//' "$here/rust.rs.in" > src/bin/scalar.rs
    export CARGO_TARGET_DIR="$phase/../../compare/target"
    cargo build --release --locked --bins
    for api in scalar simd; do strip -o "rust-$api" "$CARGO_TARGET_DIR/release/$api"; done
fi
build() { blood build comparison.main --release --lto thin --symbols -o "$1"; }
probe() {
    local backend=$1 bits=$2 try='' ir="ir-$1-$2" suffix=''
    if [[ $backend == simd ]]; then try='?'; fi
    if [[ $bits == 64 ]]; then suffix=64; fi
    sed "s/SUFFIX/$suffix/g; s/BACKEND/$backend/g; s/TRY/$try/" "$here/probe.in" > client/main.blood
    build "cold-$backend-$bits"
    blood build comparison.main --release --emit ir -o "$ir"
    # Instrument only this separate probe. Count capacity*stride at destruction,
    # including pooled buffers hidden from libc; never count planning temporaries.
    for shard in "$ir"/*.ll; do
        if grep -q '^define .*@blood\$std.rt.buf_free_sized\$' "$shard"; then
            awk '/^define .*@blood\$std.rt.buf_free_sized\$/ {hook=1; found=1}
                 {print}
                 hook && /^entry_alloca:/ {print "  call void @report_drop(i64 %arg_0, i64 %arg_1, i64 %arg_2)"; hook=0}
                 END {if (found) print "declare void @report_drop(i64, i64, i64)"; if(hook) exit 1}' "$shard" > patched
            mv patched "$shard"
        fi
    done
    clang -Wno-override-module -O1 "$ir"/*.ll "$here/drop.c" -lm -o "heap-$backend-$bits"
}
for backend in scalar simd; do
    for layout in split interleaved; do
        sed "s/BACKEND/$backend/g" "$here/$layout.in" > client/main.blood
        build "$layout-$backend-sym"
        strip -o "$layout-$backend" "$layout-$backend-sym"
    done
    for bits in 32 64; do probe "$backend" "$bits"; done
done
python3 "$here/measure.py" "$phase"
