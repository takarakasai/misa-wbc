/* qpSWIFT (GPL-3.0, fetched by setup.sh, built only with feature `qpswift`)
 * behind a header-clean C entry point: qpSWIFT's headers define generic
 * macros (MAX, MIN, PRINT, MALLOC, ...) that must not leak into bridge.cpp.
 *
 * min 1/2 x'Hx + g'x  s.t.  Ae x = be,  C x <= u   (column-major, dense)
 * Multipliers: H x + g + Ae' y + C' z = 0, z >= 0 (qpSWIFT's own sign).
 *
 * qpSWIFT has no update API or warm start: every call is a full setup
 * (dense -> CSC, KKT assembly, AMD ordering, first factorisation) and a
 * Mehrotra solve. With `perm`/`perm_len` the AMD ordering of the KKT matrix
 * (after removing zero rows) is cached by the caller: a cached ordering of
 * the right length is reused (any permutation is valid; only fill-in depends
 * on it), otherwise AMD runs and the result is written back.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "qpSWIFT.h"

static uint64_t now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* Rows of C (or Ae) that are exactly zero break qpSWIFT's iteration (it
 * stalls at the iteration limit even on a trivial QP), so they are removed
 * here: a zero inequality row is satisfied iff u >= 0 (multiplier 0), a zero
 * equality row iff b == 0. Returns qpSWIFT's exit flag, or -1 when a zero
 * row is violated (infeasible). */
int misa_qpswift_solve(int n, int me, int mi, const double *h, const double *g,
                       const double *ae, const double *be, const double *ci,
                       const double *ui, int max_iter, double ftol, double otol,
                       long *perm, int perm_cap, int *perm_len, double *x,
                       double *y, double *z, int *iterations, uint64_t *setup_ns,
                       uint64_t *solve_ns) {
  uint64_t t0 = now_ns();
  int *keep_e = (int *)malloc(sizeof(int) * (size_t)(me + 1));
  int *keep_i = (int *)malloc(sizeof(int) * (size_t)(mi + 1));
  int pe = 0, m = 0, bad = 0;
  for (int i = 0; i < me; ++i) {
    int nz = 0;
    for (int j = 0; j < n && !nz; ++j) nz = ae[(size_t)j * me + i] != 0.0;
    if (nz) keep_e[pe++] = i;
    else if (be[i] != 0.0) bad = 1;
  }
  for (int i = 0; i < mi; ++i) {
    int nz = 0;
    for (int j = 0; j < n && !nz; ++j) nz = ci[(size_t)j * mi + i] != 0.0;
    if (nz) keep_i[m++] = i;
    else if (ui[i] < 0.0) bad = 1;
  }
  if (bad) {
    free(keep_e);
    free(keep_i);
    memset(x, 0, sizeof(double) * (size_t)n);
    if (me) memset(y, 0, sizeof(double) * (size_t)me);
    if (mi) memset(z, 0, sizeof(double) * (size_t)mi);
    *iterations = 0;
    *setup_ns = now_ns() - t0;
    *solve_ns = 0;
    return -1;
  }
  /* qpSWIFT divides by the number of inequalities, so it needs at least one. */
  int dummy = m == 0;
  int mm = dummy ? 1 : m;
  double *cm = (double *)malloc(sizeof(double) * (size_t)mm * (size_t)n);
  double *um = (double *)malloc(sizeof(double) * (size_t)mm);
  double *am = pe ? (double *)malloc(sizeof(double) * (size_t)pe * (size_t)n) : NULL;
  double *bm = pe ? (double *)malloc(sizeof(double) * (size_t)pe) : NULL;
  for (int j = 0; j < n; ++j) {
    for (int k = 0; k < m; ++k) cm[(size_t)j * mm + k] = ci[(size_t)j * mi + keep_i[k]];
    for (int k = 0; k < pe; ++k) am[(size_t)j * pe + k] = ae[(size_t)j * me + keep_e[k]];
  }
  for (int k = 0; k < m; ++k) um[k] = ui[keep_i[k]];
  for (int k = 0; k < pe; ++k) bm[k] = be[keep_e[k]];
  if (dummy) {
    /* A far-away inert bound x_0 <= 1e20 instead of an empty G. */
    for (int j = 0; j < n; ++j) cm[j] = j == 0 ? 1.0 : 0.0;
    um[0] = 1e20;
  }
  int kkt = n + pe + mm;
  qp_int *p = NULL;
  if (perm && *perm_len == kkt) {
    /* QP_CLEANUP_dense frees the permutation it was given. */
    p = (qp_int *)malloc((size_t)kkt * sizeof(qp_int));
    for (int i = 0; i < kkt; ++i) p[i] = perm[i];
  }
  QP *qp = QP_SETUP_dense(n, mm, pe, (double *)h, am, cm, (double *)g, um, bm,
                          p, COLUMN_MAJOR_ORDERING);
  qp->options->maxit = max_iter;
  /* qpSWIFT tests ||r|| < reltol / sqrt(3) on the absolute (unscaled)
   * residual norms and s'z/m < abstol. With large data (e.g. condensed MPC,
   * |c| ~ 1e8) an absolute 1e-7 is below rounding and it never stops, so
   * the residual tolerance is scaled by the size of the data:
   * max(1, |c|inf, |u|inf, |b|inf). */
  double mag = 1.0;
  for (int j = 0; j < n; ++j) mag = fabs(g[j]) > mag ? fabs(g[j]) : mag;
  for (int k = 0; k < m; ++k) mag = fabs(um[k]) > mag ? fabs(um[k]) : mag;
  for (int k = 0; k < pe; ++k) mag = fabs(bm[k]) > mag ? fabs(bm[k]) : mag;
  qp->options->reltol = ftol * mag;
  qp->options->abstol = otol;
  if (perm && !p && kkt <= perm_cap && qp->stats->AMD_RESULT >= 0) {
    for (int i = 0; i < kkt; ++i) perm[i] = qp->kkt->P[i];
    *perm_len = kkt;
  }
  uint64_t t1 = now_ns();
  qp_int flag = QP_SOLVE(qp);
  uint64_t t2 = now_ns();
  memcpy(x, qp->x, (size_t)n * sizeof(double));
  if (me) memset(y, 0, sizeof(double) * (size_t)me);
  if (mi) memset(z, 0, sizeof(double) * (size_t)mi);
  for (int k = 0; k < pe; ++k) y[keep_e[k]] = qp->y[k];
  for (int k = 0; k < m; ++k) z[keep_i[k]] = qp->z[k];
  *iterations = (int)qp->stats->IterationCount;
  QP_CLEANUP_dense(qp);
  free(keep_e);
  free(keep_i);
  free(cm);
  free(um);
  free(am);
  free(bm);
  *setup_ns = t1 - t0;
  *solve_ns = t2 - t1;
  return (int)flag;
}
