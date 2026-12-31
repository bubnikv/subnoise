#!/bin/sh
# Streaming kernel benchmark for any target: builds dcwsbench with the local C compiler (cc, gcc or clang; Termux:
# pkg install clang), checks its outputs against the reference, measures speed, writes report.txt.
#   sh run.sh            # all models, 1 and 16 channels per call, single thread
#   QUICK=1 sh run.sh    # d96 only, fewer repetitions
# Close other programs; on a Raspberry Pi or a phone keep it cool and on power (the report shows frequency and
# temperature before and after, and whether the last repetition was slower than the first: throttling).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
CC=${CC:-$(command -v cc || command -v clang || command -v gcc)}
T=$($CC -dumpmachine)
case "$T" in
  x86_64*) ISA="-march=x86-64-v3"; ISA_NAME="AVX2+FMA"
           if grep -qw avx_vnni /proc/cpuinfo 2>/dev/null; then ISA="$ISA -mavxvnni"; ISA_NAME="AVX2+FMA+AVX-VNNI"
           elif grep -qw avx512_vnni /proc/cpuinfo 2>/dev/null && grep -qw avx512vl /proc/cpuinfo 2>/dev/null; then
             ISA="$ISA -mavx512f -mavx512vl -mavx512vnni -mprefer-vector-width=256"; ISA_NAME="AVX2+FMA+AVX-512 VNNI"
           fi ;;
  aarch64*|arm64*) ISA="-march=armv8-a"; ISA_NAME="NEON (AArch64)"
           grep -qw asimddp /proc/cpuinfo 2>/dev/null && { ISA="-march=armv8.2-a+dotprod"; ISA_NAME="NEON (AArch64, dotprod)"; } ;;
  arm*hf*|armv7*) ISA="-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard"; ISA_NAME="NEON (AArch32, VFPv4)" ;;
  *) ISA=""; ISA_NAME="portable C" ;;
esac
REP="$HERE/report.txt"
info() {
  echo "date: $(date -u +%FT%TZ)"
  echo "uname: $(uname -a)"
  echo "compiler: $CC ($T): $($CC --version 2>&1 | head -1)"
  grep -m1 -E 'model name|Hardware|Model' /proc/cpuinfo 2>/dev/null || true
  grep -m1 -E '^Features|^flags' /proc/cpuinfo 2>/dev/null | cut -c1-200 || true
  echo "cpus: $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo ?)"
  [ -r /proc/device-tree/model ] && echo "board: $(tr -d '\0' < /proc/device-tree/model)"
  [ -r /sys/firmware/devicetree/base/model ] && echo "board: $(tr -d '\0' < /sys/firmware/devicetree/base/model)"
  return 0
}
state() {   # frequencies (MHz) and temperatures (C) where readable
  f=$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null | awk '{printf "%d ", $1/1000}')
  t=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | awk '{printf "%.0f ", $1/1000}')
  echo "$1: cpu MHz [${f:-n/a}] temp C [${t:-n/a}]"
}
{
  info
  echo "build: $CC -O3 $ISA -ffast-math ($ISA_NAME); compiler defaults (baseline: SSE2 on x86-64); portable C"
} | tee "$REP"
$CC -O3 $ISA -ffast-math -o dcwsbench dcwsbench.c -lm
$CC -O3 -ffast-math -o dcwsbench_baseline dcwsbench.c -lm               # compiler defaults: SSE2 on x86-64
$CC -O3 -ffast-math -DDCWS_NO_SIMD -o dcwsbench_c dcwsbench.c -lm      # portable C
MODELS=${MODELS:-$(ls models/*.dcws | sed 's#models/##; s#\.dcws##')}
REPS=5
[ "${QUICK:-0}" = 1 ] && { MODELS=d96; REPS=3; }
state before | tee -a "$REP"
fail=0
for m in $MODELS; do
  for b in dcwsbench dcwsbench_baseline dcwsbench_c; do
    for c in 1 16; do
      [ $b != dcwsbench ] && [ $c = 16 ] && continue
      line=$(./$b models/$m.dcws mags.bin --nch $c --reps $REPS --ref ref/$m.bin 2>&1) || fail=1
      printf '%s %s nch %s: %s\n' "$m" "$b" "$c" "$(echo "$line" | tr '\n' ' ')" | tee -a "$REP"
      if [ $b = dcwsbench ]; then   # int8 matrix layers (fast with AVX-VNNI / dotprod; speed only, no parity here)
        line=$(./$b models/$m.dcws mags.bin --nch $c --reps $REPS --int8 1 2>&1) || true
        printf '%s %s nch %s int8: %s\n' "$m" "$b" "$c" "$(echo "$line" | tr '\n' ' ')" | tee -a "$REP"
        line=$(./$b models/$m.dcws mags.bin --nch $c --reps $REPS --int8 1 --attn8 1 2>&1) || true
        printf '%s %s nch %s int8+attn8: %s\n' "$m" "$b" "$c" "$(echo "$line" | tr '\n' ' ')" | tee -a "$REP"
      fi
    done
  done
done
# e04 (DeepCW v2 narrow, the cost yardstick): its fused window kernel (SDRIAK's dcwn, C++), the same audio as
# e04's stitcher windows (6 s windows every 3 s), one channel; parity against the reference machine
CXX=${CXX:-$(command -v c++ || command -v clang++ || command -v g++ || true)}
E04=0
if [ -n "$CXX" ] && [ -f models/e04.fused ]; then
  D=dcwn
  case "$T" in
    x86_64*) $CXX -O3 -mavx2 -mfma -c -o avx2.o $D/deepcw_narrow_kernel_avx2.cpp ;;
    *) $CXX -O3 -c -o avx2.o $D/deepcw_narrow_kernel_avx2.cpp ;;
  esac
  $CXX -O3 -ffp-contract=off -c -o fused.o $D/deepcw_narrow_fused.cpp
  $CXX -O3 -o e04bench -x c++ e04bench.c -x none avx2.o fused.o $D/dcwn_capi.cpp $D/skim_sha256.cpp \
    $D/deepcw_narrow_kernel_generic.cpp $D/deepcw_narrow_kernel_sse.cpp $D/deepcw_narrow_kernel_neon.cpp -lm && E04=1
  rm -f avx2.o fused.o
fi
if [ $E04 = 1 ]; then
  echo "e04 build: $CXX -O3 (dcwn picks its SIMD at load)" | tee -a "$REP"
  line=$(./e04bench models/e04.fused tiles.bin --reps $REPS --ref ref/e04.bin 2>&1) || fail=1
  printf 'e04 e04bench nch 1: %s\n' "$(echo "$line" | tr '\n' ' ')" | tee -a "$REP"
else
  echo "e04: no C++ compiler (Termux: pkg install clang; Debian: sudo apt install g++): skipped" | tee -a "$REP"
fi
# all cores at once (a skimmer's load): one copy per CPU; d96 and mr96 at 16 channels per call, e04 per channel;
# shared caches, memory bandwidth and heat show as a higher per-copy CPU time than the single-copy figures above
N=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
allcores() {   # NAME COMMAND...
  name=$1; shift
  i=0
  while [ $i -lt "$N" ]; do "$@" > par.$i.txt 2>&1 & i=$((i + 1)); done
  wait
  cat par.*.txt | awk -v n="$N" -v m="$name" '{for (i = 1; i <= NF; i++) if ($i == "min") s += $(i + 1)} END {
    printf "%s all cores (%d copies at once): mean cpu_ms_per_chs %.4f, channels_per_core %.0f, machine %.0f\n",
           m, n, s / n, 1 / (s / n) * 1000, n * 1000 / (s / n)}' | tee -a "$REP"
  rm -f par.*.txt
}
[ "${QUICK:-0}" = 1 ] || {
  allcores "d96 (nch 16)" ./dcwsbench models/d96.dcws mags.bin --nch 16 --reps 3
  allcores "d96 int8+attn8 (nch 16)" ./dcwsbench models/d96.dcws mags.bin --nch 16 --reps 3 --int8 1 --attn8 1
  [ -f models/mr96.dcws ] && allcores "mr96 (nch 16)" ./dcwsbench models/mr96.dcws mags.bin --nch 16 --reps 3
  [ -f models/mr96.dcws ] && allcores "mr96 int8+attn8 (nch 16)" ./dcwsbench models/mr96.dcws mags.bin --nch 16 --reps 3 --int8 1 --attn8 1
  [ $E04 = 1 ] && allcores "e04" ./e04bench models/e04.fused tiles.bin --reps 3
}
state after | tee -a "$REP"
[ $fail = 0 ] && echo "all parity checks passed" | tee -a "$REP" || echo "SOME PARITY CHECKS FAILED" | tee -a "$REP"
echo "report: $REP (send it back)"
