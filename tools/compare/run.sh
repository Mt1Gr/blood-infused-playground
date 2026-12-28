#!/usr/bin/env bash
set -euo pipefail
tool=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$tool/../.." && pwd)
scratch="$root/.amp/in/orb-backup/compare"
mode=${1:-all}
phase=''
target=()
case "$mode" in
    all|check|bench|inverse) ;;
    snapshot)
        [[ $# == 2 && $2 =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'usage: run.sh snapshot NAME' >&2; exit 2; }
        phase="$scratch/../phases/$2"
        [[ ! -e $phase ]] || { echo "Snapshot $2 already exists" >&2; exit 2; }
        mode=check ;;
    check-arm64) target=(--target aarch64-linux-gnu) ;;
    check-wasm) target=(--target wasm32-wasip1) ;;
    *) echo 'usage: tools/compare/run.sh [all|check|check-arm64|check-wasm|bench|inverse|snapshot NAME]' >&2; exit 2;;
esac
if ! command -v cargo >/dev/null && [[ -f "$HOME/.cargo/env" ]]; then source "$HOME/.cargo/env"; fi
mkdir -p "$scratch"
export CARGO_TARGET_DIR="$scratch/target"
cargo build --locked --release --manifest-path "$tool/Cargo.toml"
# Exercise the public API from a separate consumer without editing the package.
stage=$(mktemp -d "$scratch/build.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/bloodfft" "$stage/client"
cp -- "$root"/*.blood "$stage/bloodfft/"
# In a Blood workspace the toolchain pin belongs to the root manifest.
pin=$(sed -n '/toolchain:/p' "$root/package.blood")
sed '/toolchain:/d' "$root/package.blood" > "$stage/bloodfft/package.blood"
printf 'Workspace { members: ["bloodfft", "client"]\n%s\n}\n' "$pin" > "$stage/workspace.blood"
cp -- "$tool/driver.blood.in" "$stage/client/driver.blood"
cp -- "$tool/precision.blood.in" "$stage/client/single.blood"
sed 's/f32/f64/g; s/bloodfft.Plan\b/bloodfft.Plan64/g; s/bloodfft.Complex/bloodfft.Complex64/g' \
    "$tool/precision.blood.in" > "$stage/client/double.blood"
cat > "$stage/client/package.blood" <<'EOF'
Package { name: "comparison", entry: "comparison.main", deps: [Dep { name: "bloodfft" }] }
EOF
(
    cd -- "$stage/client"
    blood check
    blood build comparison.main "${target[@]}" -o "$stage/blood-compare"
)
checker="$CARGO_TARGET_DIR/release/bloodfft-compare"
if [[ "$mode" != bench && "$mode" != inverse ]]; then
    report="$scratch/${mode/all/check}.txt"
    case "$mode" in
        check-arm64) qemu-aarch64 -L /usr/aarch64-linux-gnu "$stage/blood-compare" check ;;
        check-wasm)
            # WASI writes synchronously. Use a regular file rather than a nonblocking pipe.
            node -e '
                const wasi = new (require("node:wasi").WASI)({version:"preview1", args:["blood-compare", "check"]});
                const moduleBytes = require("node:fs").readFileSync(process.argv[1]);
                WebAssembly.instantiate(moduleBytes, wasi.getImportObject()).then(x => wasi.start(x.instance));
            ' "$stage/blood-compare" > "$stage/bins.tsv"
            cat "$stage/bins.tsv" ;;
        *) "$stage/blood-compare" check ;;
    esac | "$checker" check > "$report"
    tail -n 1 "$report"
    if [[ -n ${phase:-} ]]; then
        mkdir -p "$scratch/../phases"
        mkdir "$phase" "$phase/src"
        cp "$stage/bloodfft/"*.blood "$phase/src/"
        cp "$root/package.blood" "$phase/src/"
        cp "$stage/blood-compare" "$report" "$phase/"
        printf 'Snapshot: %s\n' "$phase"
    fi
fi
for direction in bench inverse; do
    if [[ "$mode" == all || "$mode" == "$direction" ]]; then
        times="$scratch/blood-$direction.tsv"
        "$stage/blood-compare" "$direction" > "$times"
        "$checker" "$direction" < "$times" | tee "$scratch/$direction.csv"
    fi
done
printf 'Results: %s\n' "$scratch"
