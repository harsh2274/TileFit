#!/bin/bash
# Builds, tests and benchmarks the encoder on a Jetson, including power draw.
# Usage: ./run_jetson.sh [label] [scene.raw ...]
#   label    names the results folder, e.g. the power mode (default: run)
#   scenes   default: Landsat_Data/**/*.raw
# Environment: SECONDS_PER_LOAD (default 15), RUNS (default 5).
set -euo pipefail
cd "$(dirname "$0")"

label="${1:-run}"
[ "$#" -gt 0 ] && shift
load_seconds="${SECONDS_PER_LOAD:-15}"
runs="${RUNS:-5}"
width=4096
height=4096
bands=7
exe="${EXE:-./gpu_lossless_encode}"
output="Eval_output/Jetson/$label"
reference="Eval_output/Landsat_Benchmark/landsat_benchmark.csv"

scenes=("$@")
if [ "${#scenes[@]}" -eq 0 ]; then
    mapfile -t scenes < <(find Landsat_Data -name '*.raw' | sort)
fi
if [ "${#scenes[@]}" -eq 0 ]; then
    echo "No scenes found: copy .raw files into Landsat_Data/ first." >&2
    exit 1
fi
if [ -e "$output" ]; then
    echo "Refusing to overwrite $output; pass a different label." >&2
    exit 1
fi
mkdir -p "$output"
work="$(mktemp -d)"
monitor=""
stop_monitor() {
    if [ -n "$monitor" ]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=""
    fi
}
trap 'stop_monitor; rm -rf "$work"' EXIT

if ! command -v nvcc >/dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

echo "== System"
{
    date
    cat /proc/device-tree/model 2>/dev/null | tr -d '\0' || true
    echo
    cat /etc/nv_tegra_release 2>/dev/null || true
    uname -a
    g++ --version | head -1
    nvcc --version 2>/dev/null | tail -2 || true
    nvpmodel -q 2>/dev/null || true
    grep MemTotal /proc/meminfo || true
} | tee "$output/system.txt"

if [ -z "${EXE:-}" ]; then
    echo "== Build"
    # Both flags stop multiply-add fusion, which would make the CPU and GPU
    # round the fitted weights differently.
    build=(nvcc -O2 -fmad=false --std=c++17 -Xcompiler -ffp-contract=off
           -Xcompiler -pthread gpu_lossless_encode.cu -o gpu_lossless_encode)
    "${build[@]}" -arch=native || "${build[@]}"
fi

echo "== Codec tests"
for codec in tile band; do
    g++ -O2 -std=c++17 -ffp-contract=off -pthread "tests/test_${codec}_codec.cpp" \
        -o "$work/test_$codec"
    "$work/test_$codec" | tee -a "$output/tests.txt"
done

echo "== Correctness and speed"
echo "scene,encoded_bytes,windows_bytes,gpu_ms,cpu_ms,decode_ms" > "$output/speed.csv"
mean() { awk -F, -v name="$1" '$1 == name { sum += $NF; n++ } END { printf "%.3f", sum / n }' "$2"; }
for scene in "${scenes[@]}"; do
    name="$(basename "$scene")"
    name="${name%%_01_T*}"
    # bench-bands fails if the GPU and CPU files are not byte-identical.
    "$exe" bench-bands "$scene" "$work/scene.tbc" $width $height $bands "$runs" \
        > "$output/$name.txt"
    "$exe" decode "$work/scene.tbc" "$work/scene.raw" >> "$output/$name.txt"
    cmp "$scene" "$work/scene.raw"
    bytes="$(wc -c < "$work/scene.tbc" | tr -d ' ')"
    expected="$(awk -F, -v name="$name" '
        NR == 1 { for (i = 1; i <= NF; i++) if ($i == "band_bytes") column = i }
        $1 == name { print $column }' "$reference" | tr -d '\r')"
    row="$name,$bytes,$expected,$(mean gpu "$output/$name.txt"),$(mean cpu "$output/$name.txt"),$(mean decode "$output/$name.txt")"
    echo "$row" >> "$output/speed.csv"
    echo "$row  exact"
    if [ -n "$expected" ] && [ "$bytes" != "$expected" ]; then
        echo "WARNING: size differs from the Windows result for $name" >&2
    fi
    rm -f "$work/scene.tbc" "$work/scene.raw"
done

if ! command -v tegrastats >/dev/null; then
    echo "tegrastats not found; skipping power measurement." >&2
    exit 0
fi

echo "== Power (${load_seconds}s each: idle, GPU, CPU)"
start_monitor() {
    tegrastats --interval 200 > "$output/tegrastats_$1.txt" &
    monitor=$!
}
# Mean of the instantaneous reading of every power rail, in milliwatts. The
# digits/digits pattern also matches RAM and SWAP, which are skipped by name.
rails() {
    awk -v phase="$1" '
        { for (i = 2; i <= NF; i++)
            if ($i ~ /^[0-9]+(mW)?\/[0-9]+(mW)?$/ &&
                $(i - 1) ~ /^(VDD|VIN|POM|GPU|CPU|SOC|CV|SYS|NC)/) {
                split($i, value, "/"); sub(/mW/, "", value[1])
                sum[$(i - 1)] += value[1]; count[$(i - 1)]++ } }
        END { for (rail in sum) printf "%s,%s,%.0f\n", phase, rail, sum[rail] / count[rail] }
    ' "$output/tegrastats_$1.txt" | sort
}
echo "phase,rail,mean_mw" > "$output/power.csv"
start_monitor idle
sleep "$load_seconds"
stop_monitor
rails idle >> "$output/power.csv"
for device in gpu cpu; do
    "$exe" sustain-bands $device "${scenes[0]}" $width $height $bands \
        "$load_seconds" > "$work/sustain.txt" &
    load=$!
    # Sample only after loading and warm-up have finished.
    until grep -q '^start' "$work/sustain.txt" 2>/dev/null; do
        kill -0 "$load" 2>/dev/null || { wait "$load"; exit 1; }
        sleep 0.1
    done
    start_monitor "$device"
    wait "$load"
    stop_monitor
    grep '^sustained' "$work/sustain.txt" | tee -a "$output/sustained.txt"
    rails "$device" >> "$output/power.csv"
done
cat "$output/power.csv"

# Whole-module power is VDD_IN, or POM_5V_IN on older boards. AGX boards have no
# such rail, so their rails must be interpreted by hand.
awk -F, -v raw_bits=$((width * height * bands * 16)) '
    FILENAME ~ /power/ { if ($2 == "VDD_IN" || $2 == "POM_5V_IN") watts[$1] = $3 / 1000; next }
    { ms[$2] = $4 }
    END {
        for (device in ms) {
            gbps = raw_bits / ms[device] / 1e6
            line = sprintf("%s: %.1f ms/scene, %.2f Gb/s", device, ms[device], gbps)
            if (device in watts)
                line = line sprintf(", %.2f W, %.0f Mb/s/W, %.2f J/scene (idle %.2f W)",
                    watts[device], gbps * 1000 / watts[device],
                    watts[device] * ms[device] / 1000, watts["idle"])
            print line
        }
    }' "$output/power.csv" "$output/sustained.txt" | tee "$output/summary.txt"
echo "Results are in $output"
