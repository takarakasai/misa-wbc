#!/usr/bin/env bash
set -euo pipefail
root="${MISA_QP_NATIVE_ROOT:-/tmp/articara-native-qp}"
# CMake >= 4 rejects cmake_minimum_required(< 3.5), which the pinned OSQP uses.
export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
mkdir -p "$root"
fetch() {
  if [ ! -d "$root/$1/.git" ]; then git clone "$2" "$root/$1"; fi
  git -C "$root/$1" checkout --detach "$3"
}
fetch proxsuite https://github.com/Simple-Robotics/proxsuite.git e701292db6b6f0941c2ddf68be3772d0fae30754
fetch eiquadprog https://github.com/stack-of-tasks/eiquadprog.git ec402b4dbcce32fd936fd39a3c6fc32f08b35a54
fetch qpoases https://github.com/coin-or/qpOASES.git 51d3fbea30142d3acbf40cf7a1c519efc27ea67b
fetch osqp https://github.com/osqp/osqp.git 0dd00a578cf1c2691c5c379965d504c75bf6cfad
fetch hpipm https://github.com/giaf/hpipm.git bad1123a96136fce3cdd8bbcbe24b853d012b840
fetch daqp https://github.com/darnstrom/daqp.git 08b456a40387969999c977dc51a6b4cbf4569deb # v0.12.1
fetch elastiqp https://github.com/StanfordASL/elastiqp.git e1ad2a6200414f7fd2c147e96880b8f48b59dd1a # v0.2.1
fetch piqp https://github.com/PREDICT-EPFL/piqp.git 27bfe3a9aa98c6a281ccd43f8745cc7c7bdfb442 # v0.8.2
fetch qpswift https://github.com/qpSWIFT/qpSWIFT.git 24608b671d0e7ecde4d14ee8530d1656d6940fd1 # GPL-3.0, built only with feature qpswift
fetch blasfeo https://github.com/giaf/blasfeo.git 60493284741b3e4e5b0bf25155221d4b5f0b2232
git -C "$root/osqp" submodule update --init --recursive
mkdir -p "$root/generated/proxsuite" "$root/generated/eiquadprog"
cat > "$root/generated/proxsuite/config.hpp" <<'CONFIG'
#pragma once
#define PROXSUITE_MAJOR_VERSION 0
#define PROXSUITE_MINOR_VERSION 7
#define PROXSUITE_PATCH_VERSION 2
#define PROXSUITE_VERSION_AT_LEAST(a,b,c) ((a)<0 || ((a)==0 && ((b)<7 || ((b)==7 && (c)<=2))))
CONFIG
cat > "$root/generated/eiquadprog/config.hpp" <<'CONFIG'
#pragma once
#define EIQUADPROG_DLLAPI
CONFIG
cmake -S "$root/osqp" -B "$root/osqp/build" -DCMAKE_BUILD_TYPE=Release -DUNITTESTS=OFF -DDLONG=OFF -DPRINTING=OFF -DPROFILING=ON
cmake --build "$root/osqp/build" --parallel 2
cmake -S "$root/blasfeo" -B "$root/blasfeo/build" -DCMAKE_BUILD_TYPE=Release -DTARGET=GENERIC -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX="$root/install"
cmake --build "$root/blasfeo/build" --parallel 2
cmake --install "$root/blasfeo/build"
cmake -S "$root/hpipm" -B "$root/hpipm/build" -DCMAKE_BUILD_TYPE=Release -DTARGET=GENERIC -DBUILD_SHARED_LIBS=OFF -DBLASFEO_PATH="$root/install" -DCMAKE_INSTALL_PREFIX="$root/install"
cmake --build "$root/hpipm/build" --parallel 2
cmake --install "$root/hpipm/build"
cmake -S "$root/piqp" -B "$root/piqp/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_BLASFEO=ON -DBUILD_WITH_EIGEN_MAX_ALIGN_BYTES=ON -DBUILD_SHARED_LIBS=OFF -DBUILD_C_INTERFACE=OFF -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -Dblasfeo_DIR="$root/install"
cmake --build "$root/piqp/build" --parallel 2
