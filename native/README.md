# Native QP adapters

Run `bash native/setup.sh` (from this crate's root). This fetches
fixed Git revisions (ProxSuite, Eiquadprog, qpOASES, OSQP, HPIPM, BLASFEO,
DAQP, ElastiQP, PIQP, qpSWIFT) and builds OSQP, HPIPM, BLASFEO and PIQP beneath
`/tmp/articara-native-qp`. Override with `MISA_QP_NATIVE_ROOT` both when running
setup and Cargo. Requires Git, CMake, a C++17 compiler and Eigen 3 headers
(`/usr/include/eigen3`; validated with system Eigen 3.4.0). Setup does not modify system installations. Dependency
licenses remain in each checkout; deployment must retain their notices
(including LGPL obligations for qpOASES).

Features are `proxqp`, `eiquadprog`, `qpoases`, `osqp`, `hpipm`, `daqp`,
`daqp_multistage`, `elastiqp`, `piqp`, `qpswift`, and the aggregate
`native-all` (everything but `qpswift`). No native dependency is built or linked with default features.
Example validation from the root:

```
cargo test -p misa-wbc --lib --features misa-wbc/native-all native_tests
```

The bridge preserves column-major Rust matrices, transforms sign conventions
for Eiquadprog/qpOASES/HPIPM, and returns original backend codes. Nonfinite QP
inputs are rejected before FFI. Rust dimensions are checked before pointer use;
C++ exceptions become numerical failure. OSQP uses fixed full upper-triangle P
and dense A CSC structure; it does not measure a tuned sparse application layout.

`QpWorkspace` retains ProxQP update state, qpOASES SQProblem hotstart state, and
OSQP matrix/factorization state. Matrix-value updates are supported. `clear()`
destroys the native context. Dimension/backend changes rebuild it. Callers must
clear when contact IDs or row meanings change despite identical dimensions.
Cloning a workspace clones the primal/dual seeds but creates a fresh native
context. DAQP (v0.12.1; Arnström, Bemporad & Axehill, IEEE TAC 2022) keeps a
persistent model in the workspace: when `H` and the stacked constraint matrix
are unchanged it updates only the linear term and bounds and starts from the
previous working set (the MPC case); a changed `H` or constraint matrix forms
a new LDP, which clears the working set. Its sources are compiled by
`build.rs` (no CMake step; the BLASFEO-based multistage solver is left out).
ElastiQP (v0.2.1; Morton et al. 2026) relaxes every inequality with an ℓ1
penalty (`MISA_ELASTIQP_PENALTY`, default 1e6): a feasible QP gets its exact
solution, an infeasible one the least-violating point with status
`Infeasible`. It keeps its solver (factorisation, working set) in the
workspace. PIQP (v0.8.2, built with BLASFEO) runs as `Piqp` (dense KKT),
`PiqpSparse` (sparse LDLᵀ on the data's nonzeros, P upper triangle) and
`PiqpMultistage` (sparse with the block-tridiagonal multistage KKT, for
stage-ordered QPs); its workspace keeps the solver and re-runs setup when
the sparsity pattern changes.

`ocp::solve_ocp` / `solve_ocp_warm` take any backend: `Hpipm` uses HPIPM's
OCP interface, `Daqp` with feature `daqp_multistage` DAQP's multistage
(Riccati) solver, which keeps its model in the workspace and shifts the
working set by one stage when that fits (MPC), and every other backend the
stage-ordered QP of `ocp::to_qp`.

Eiquadprog and HPIPM currently perform cold solves. HPIPM's separate
`ocp::solve_ocp` directly uses its OCP interface and classical Riccati recursion;
it also performs cold solves.

qpOASES options come from `MISA_QPOASES_OPTIONS` at run time: `reliable`
(default, unchanged behaviour), `default` or `mpc`. The preset changes the
measured speed by an order of magnitude or more, so benchmarks must state it.

`examples/solver_bench.rs` runs every built backend on the same WBC, MPC and
random QP sequences (cold and warm) and reports success rate under the
independent `qp_check` residuals, median / p99 / max time, iterations and the
deviation from the reference backend.

Timing diagnostics separate conversion, setup, update and solve. qpOASES
`init`/`hotstart` combine internal setup/update with solving, so that combined
native call is recorded as solve; it cannot be decomposed further by this API.
OSQP matrix updates can refactorize; those costs are in update. The first solve
in a warm replay is necessarily cold. ProxQP explicitly checks the duality gap as well as primal/stationary residuals;
this is essential when an active bound moves during warm replay.
ProxQP is built without SIMD optional
headers, BLASFEO uses GENERIC architecture, and this baseline must not be
presented as hardware-tuned best performance.

Pinned revisions are recorded explicitly in `setup.sh`. Each native backend is
independently optional, and selecting a backend without its feature fails with
an explicit configuration error. `QpSolution::diagnostics` is additive; older
internal backends leave it absent. Clarabel records its exact status, including
`AlmostSolved`, while its legacy coarse status mapping is preserved.

qpSWIFT (Pandala, Ding & Park, IEEE RA-L 2019; feature `qpswift`) is GPL-3.0:
it is fetched by `setup.sh`, never vendored, and left out of `native-all`, so a
build links it only when asked for; a binary that does is subject to the GPL.
Its C sources and `native/qpswift_shim.c` are compiled by `build.rs`; the shim
keeps qpSWIFT's generic macros out of `bridge.cpp`. qpSWIFT is a sparse
primal-dual interior point with no update API or warm start: every solve is a
full setup (dense to CSC, KKT assembly, AMD ordering, first factorisation). A
workspace keeps only the AMD ordering. The shim removes all-zero constraint
rows (qpSWIFT stalls on them; such a row is feasible iff its right side
allows 0) and scales qpSWIFT's absolute residual tolerance by the data size
`max(1, |c|∞, |bi|∞, |be|∞)` (otherwise QPs with large entries, e.g. a
condensed MPC with |c| ~ 1e8, never meet an absolute 1e-7).
