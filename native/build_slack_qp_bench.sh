#!/usr/bin/env bash
# Builds native/slack_qp_bench.cpp against the DAQP and qpOASES checkouts of
# native/setup.sh (same flags as build.rs: -O3, generic target).
set -euo pipefail
root="${MISA_QP_NATIVE_ROOT:-/tmp/articara-native-qp}"
out="${1:-/tmp/slack_qp_bench}"
obj="$(mktemp -d)"
for f in "$root"/daqp/src/*.c; do
  [ "$(basename "$f")" = multistage.c ] && continue
  gcc -O3 -DPROFILING -I"$root/daqp/include" -c "$f" -o "$obj/$(basename "$f").o"
done
g++ -O3 -std=c++17 -D__SUPPRESSANYOUTPUT__ -I"$root" -I"$root/qpoases/include" \
  "$(dirname "$0")/slack_qp_bench.cpp" "$root"/qpoases/src/*.cpp "$obj"/*.o -o "$out"
rm -rf "$obj"
echo "built $out"
