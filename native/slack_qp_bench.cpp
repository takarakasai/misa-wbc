// The slack QPs of examples/slack_qp_bench.rs solved with the C DAQP and
// qpOASES (the problems are rebuilt from the dump that example writes).
//
//   cargo run --release --example slack_qp_bench -- /tmp/slack_dump.bin
//   bash native/build_slack_qp_bench.sh && /tmp/slack_qp_bench /tmp/slack_dump.bin
//
// Methods per QP (warm: one workspace across the ticks, matrices updated
// every tick; cold: a fresh setup per tick):
//   daqp explicit [ridge]  the 14-variable QP with explicit slacks
//   daqp soft [ridge]      slacks eliminated: DAQP soft constraints
//   qpoases mpc/reliable   explicit slacks, SQProblem hotstart
#include <daqp/include/api.h>
#include <daqp/include/utils.h>
#include <qpOASES.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using V = std::vector<double>;
static const int N = 7;
static const double TAU_MAX[7] = {87, 87, 87, 87, 12, 12, 12};
static const int HARD[4] = {1, 3, 5, 6};
static double W_SLACK = 1.0;
static const double RHO_L1 = 10.0, BIG = 1e30;

struct Tick { double m[49], h[7], j[42], b[6], p[7], lb[7], ub[7]; };

struct Qp {
  int n, m, ms = 0;
  V h, f, a, bu, bl, lb, ub;  // lb/ub: variable bounds (qpOASES only)
  std::vector<int> sense;
  int soft_from = 1 << 30;
};

enum Kind { QUAD, L1 };

static void core(const Tick& t, Kind k, double ridge, V& h, V& f) {
  h.assign(N * N, 0); f.assign(N, 0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      for (int i = 0; i < 6; ++i) h[r * N + c] += t.j[i * N + r] * t.j[i * N + c];
  for (int r = 0; r < N; ++r)
    for (int i = 0; i < 6; ++i) f[r] -= t.j[i * N + r] * t.b[i];
  double reg = k == QUAD ? 1e-12 + ridge : 1e-2 + 1e-6 + ridge;
  for (int r = 0; r < N; ++r) h[r * N + r] += reg;
  if (k == L1) for (int r = 0; r < N; ++r) f[r] -= 1e-2 * t.p[r];
}

static Qp qp1(const Tick& t) {
  Qp q; q.n = N; q.m = 4;
  core(t, L1, 0, q.h, q.f);  // EE + posture 1e-2 + 1e-6: same as qp1 in Rust
  q.a.assign(4 * N, 0);
  for (int r = 0; r < 4; ++r) { q.a[r * N + HARD[r]] = 1; q.bu.push_back(t.ub[HARD[r]]); q.bl.push_back(t.lb[HARD[r]]); }
  q.sense.assign(4, 0);
  return q;
}

// scaled: slack variable w' = sqrt(W) w, so its Hessian block is I.
static Qp explicit_qp(const Tick& t, Kind k, double ridge, double sridge, bool scaled = false) {
  double c = scaled ? 1.0 / std::sqrt(W_SLACK) : 1.0;
  Qp q; int n = 2 * N; q.n = n;
  V hv, fv; core(t, k, ridge, hv, fv);
  q.h.assign(n * n, 0); q.f.assign(n, 0);
  for (int r = 0; r < N; ++r) { for (int c = 0; c < N; ++c) q.h[r * n + c] = hv[r * N + c]; q.f[r] = fv[r]; }
  for (int i = 0; i < N; ++i) {
    if (k == QUAD) q.h[(N + i) * n + N + i] = (scaled ? 1.0 : W_SLACK) + sridge;
    else { q.h[(N + i) * n + N + i] = sridge; q.f[N + i] = RHO_L1; }
  }
  int m = 4 + 3 * N; q.m = m;
  q.a.assign(m * n, 0); q.bu.assign(m, 0); q.bl.assign(m, 0); q.sense.assign(m, 0);
  for (int r = 0; r < 4; ++r) { q.a[r * n + HARD[r]] = 1; q.bu[r] = t.ub[HARD[r]]; q.bl[r] = t.lb[HARD[r]]; }
  for (int i = 0; i < N; ++i) {
    int ru = 4 + i, rl = 4 + N + i, rw = 4 + 2 * N + i;
    for (int c = 0; c < N; ++c) { q.a[ru * n + c] = t.m[i * N + c]; q.a[rl * n + c] = t.m[i * N + c]; }
    q.a[ru * n + N + i] = -c; q.bu[ru] = TAU_MAX[i] - t.h[i]; q.bl[ru] = -BIG;
    q.a[rl * n + N + i] = c; q.bu[rl] = BIG; q.bl[rl] = -TAU_MAX[i] - t.h[i];
    q.a[rw * n + N + i] = 1; q.bu[rw] = BIG; q.bl[rw] = 0;
  }
  // qpOASES form: the w >= 0 rows as variable bounds (rows dropped there)
  q.lb.assign(n, -BIG); q.ub.assign(n, BIG);
  for (int i = 0; i < N; ++i) q.lb[N + i] = 0;
  return q;
}

static Qp soft_qp(const Tick& t, Kind k, double ridge) {
  Qp q; q.n = N; core(t, k, ridge, q.h, q.f);
  int m = 4 + N; q.m = m;
  q.a.assign(m * N, 0); q.bu.assign(m, 0); q.bl.assign(m, 0); q.sense.assign(m, 0);
  for (int r = 0; r < 4; ++r) { q.a[r * N + HARD[r]] = 1; q.bu[r] = t.ub[HARD[r]]; q.bl[r] = t.lb[HARD[r]]; }
  for (int i = 0; i < N; ++i) {
    for (int c = 0; c < N; ++c) q.a[(4 + i) * N + c] = t.m[i * N + c];
    q.bu[4 + i] = TAU_MAX[i] - t.h[i]; q.bl[4 + i] = -TAU_MAX[i] - t.h[i];
    q.sense[4 + i] = DAQP_SOFT;
  }
  q.soft_from = 4;
  return q;
}

// Objective of the original slack QP at qdd (minimal slacks) and the worst
// violation of the hard rows (as judge() in the Rust example).
static void judge(const Tick& t, Kind k, const double* x, double& obj, double& viol) {
  V h, f; core(t, k, 0, h, f);
  // core adds the base regularisation; remove the ridge part only (ridge=0)
  obj = 0;
  for (int r = 0; r < N; ++r) { obj += f[r] * x[r]; for (int c = 0; c < N; ++c) obj += 0.5 * x[r] * h[r * N + c] * x[c]; }
  for (int i = 0; i < N; ++i) {
    double tau = 0; for (int c = 0; c < N; ++c) tau += t.m[i * N + c] * x[c];
    double w = std::max({tau - (TAU_MAX[i] - t.h[i]), -TAU_MAX[i] - t.h[i] - tau, 0.0});
    obj += k == QUAD ? 0.5 * W_SLACK * w * w : RHO_L1 * w;
  }
  viol = 0;
  for (int r = 0; r < 4; ++r) viol = std::max({viol, x[HARD[r]] - t.ub[HARD[r]], t.lb[HARD[r]] - x[HARD[r]]});
}

using Clock = std::chrono::steady_clock;
static double us(Clock::time_point a) { return std::chrono::duration<double, std::micro>(Clock::now() - a).count(); }

struct Result { V times; std::vector<V> sols; int fails = 0; int prox = 0; std::vector<int> iters; };

struct DaqpOpt { bool soft = false; double soft_rho = 0, soft_w = 0; double eps_prox = -1; };

static Result run_daqp(const std::vector<Qp>& qps, bool warm, const DaqpOpt& o, int repeat) {
  Result r; r.times.assign(qps.size(), 1e300);
  for (int rep = 0; rep < repeat; ++rep) {
    DAQPWorkspace work{}; DAQPSettings st; daqp_default_settings(&st);
    if (o.eps_prox >= 0) st.eps_prox = o.eps_prox;
    bool ready = false;
    V h, f, a, bu, bl; std::vector<int> sense; DAQPProblem prob{};
    for (size_t k = 0; k < qps.size(); ++k) {
      const Qp& q = qps[k];
      V x(q.n), lam(q.m); DAQPResult res{}; res.x = x.data(); res.lam = lam.data();
      auto t0 = Clock::now();
      if (!warm || !ready) {
        if (ready) { work.settings = nullptr; free_daqp_workspace(&work); free_daqp_ldp(&work); work = DAQPWorkspace{}; }
        h = q.h; f = q.f; a = q.a; bu = q.bu; bl = q.bl; sense = q.sense;
        prob = DAQPProblem{q.n, q.m, 0, h.data(), f.data(), a.data(), bu.data(), bl.data(), sense.data(), nullptr, 0, 0};
        work.settings = &st;
        int flag = setup_daqp(&prob, &work, nullptr);
        if (flag < 0) { r.fails += rep == 0; r.sols.push_back(V(q.n, 0)); r.iters.push_back(0); continue; }
        if (o.soft) {
          V rho(q.m, 0), w(q.m, 0);
          for (int i = q.soft_from; i < q.m; ++i) { rho[i] = o.soft_rho; w[i] = o.soft_w; }
          daqp_set_soft_weights(&work, rho.data(), rho.data(), o.soft_w > 0 ? w.data() : nullptr, o.soft_w > 0 ? w.data() : nullptr);
        }
        ready = true;
      } else {
        std::copy(q.h.begin(), q.h.end(), h.begin()); std::copy(q.f.begin(), q.f.end(), f.begin());
        std::copy(q.a.begin(), q.a.end(), a.begin()); std::copy(q.bu.begin(), q.bu.end(), bu.begin()); std::copy(q.bl.begin(), q.bl.end(), bl.begin());
        prob.sense = work.sense;
        int flag = daqp_update_ldp(DAQP_UPDATE_Rinv | DAQP_UPDATE_M | DAQP_UPDATE_v | DAQP_UPDATE_d | DAQP_UPDATE_sense, &work, &prob);
        if (flag < 0) { r.fails += rep == 0; r.sols.push_back(V(q.n, 0)); r.iters.push_back(0); ready = false; continue; }
      }
      daqp_solve(&res, &work);
      double dt = us(t0);
      r.times[k] = std::min(r.times[k], dt);
      if (rep == 0) {
        if (res.exitflag != DAQP_EXIT_OPTIMAL && res.exitflag != DAQP_EXIT_SOFT_OPTIMAL) r.fails++;
        r.sols.push_back(x); r.iters.push_back(res.iter);
        if (work.n_prox > 0) r.prox = 1;
      }
    }
    if (ready) { work.settings = nullptr; free_daqp_workspace(&work); free_daqp_ldp(&work); }
  }
  return r;
}

static Result run_qpoases(const std::vector<Qp>& qps, bool reliable, int repeat) {
  using namespace qpOASES;
  Result r; r.times.assign(qps.size(), 1e300);
  for (int rep = 0; rep < repeat; ++rep) {
    const Qp& q0 = qps[0];
    bool has_b = !q0.lb.empty();
    int mrows = has_b ? q0.m - N : q0.m;  // explicit: the w >= 0 rows become bounds
    SQProblem qp(q0.n, mrows);
    Options opt; if (reliable) opt.setToReliable(); else opt.setToMPC();
    opt.printLevel = PL_NONE; opt.terminationTolerance = 1e-6; opt.boundTolerance = 1e-6;
    qp.setOptions(opt);
    bool init = false;
    for (size_t k = 0; k < qps.size(); ++k) {
      const Qp& q = qps[k];
      V lba(mrows), uba(mrows);
      for (int i = 0; i < mrows; ++i) { lba[i] = std::max(q.bl[i], -INFTY); uba[i] = std::min(q.bu[i], INFTY); }
      V lb, ub; if (has_b) { lb = q.lb; ub = q.ub; for (auto& v : lb) v = std::max(v, -INFTY); for (auto& v : ub) v = std::min(v, INFTY); }
      int_t nwsr = 1000;
      auto t0 = Clock::now();
      returnValue st = !init ? qp.init(q.h.data(), q.f.data(), q.a.data(), has_b ? lb.data() : nullptr, has_b ? ub.data() : nullptr, lba.data(), uba.data(), nwsr)
                             : qp.hotstart(q.h.data(), q.f.data(), q.a.data(), has_b ? lb.data() : nullptr, has_b ? ub.data() : nullptr, lba.data(), uba.data(), nwsr);
      double dt = us(t0);
      init = true;
      r.times[k] = std::min(r.times[k], dt);
      if (rep == 0) {
        V x(q.n); qp.getPrimalSolution(x.data());
        if (st != SUCCESSFUL_RETURN) r.fails++;
        r.sols.push_back(x); r.iters.push_back(nwsr);
      }
      if (st != SUCCESSFUL_RETURN) init = false;
    }
  }
  return r;
}

static double pct(V v, double p) { std::sort(v.begin(), v.end()); return v[size_t(std::lround((v.size() - 1) * p))]; }

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s dump.bin\n", argv[0]); return 1; }
  FILE* fp = std::fopen(argv[1], "rb"); if (!fp) return 1;
  double cnt; if (std::fread(&cnt, 8, 1, fp) != 1) return 1;
  std::vector<Tick> ticks(static_cast<size_t>(cnt));
  for (auto& t : ticks) if (std::fread(&t, sizeof(Tick), 1, fp) != 1) return 1;
  std::fclose(fp);
  int repeat = std::getenv("BENCH_REPEAT") ? std::atoi(std::getenv("BENCH_REPEAT")) : 5;
  const char* only = std::getenv("ONLY");
  if (std::getenv("W_SLACK")) W_SLACK = std::atof(std::getenv("W_SLACK"));

  std::printf("qp,method,mode,fails,prox,med_us,p99_us,max_us,iters_med,obj_gap_max,hard_viol_max\n");
  struct Row { std::string qp, method, mode; Result r; Kind kind; };
  std::vector<Row> rows;
  auto add = [&](std::string qp, std::string method, std::string mode, Kind k, std::function<Result()> fn) {
    if (only && !std::strstr((qp + "," + method).c_str(), only)) return;
    rows.push_back({qp, method, mode, fn(), k});
  };
  std::vector<Qp> q1; for (auto& t : ticks) q1.push_back(qp1(t));
  for (int warm = 1; warm >= 0; --warm) {
    std::string mode = warm ? "warm" : "cold";
    add("qp1", "daqp", mode, L1, [&] { return run_daqp(q1, warm, {}, repeat); });
  }
  add("qp1", "qpoases_mpc", "warm", L1, [&] { return run_qpoases(q1, false, repeat); });
  add("qp1", "qpoases_reliable", "warm", L1, [&] { return run_qpoases(q1, true, repeat); });

  for (Kind kind : {QUAD, L1}) {
    std::string name = kind == QUAD ? "qp2" : "qp2l1";
    auto ex = [&](double ridge, double sridge) { std::vector<Qp> v; for (auto& t : ticks) v.push_back(explicit_qp(t, kind, ridge, sridge)); return v; };
    auto so = [&](double ridge) { std::vector<Qp> v; for (auto& t : ticks) v.push_back(soft_qp(t, kind, ridge)); return v; };
    auto e0 = ex(0, 0);
    std::vector<Qp> es; for (auto& t : ticks) es.push_back(explicit_qp(t, kind, 0, 0, true));
    add(name, "qpoases_mpc_explicit", "warm", kind, [&] { return run_qpoases(e0, false, repeat); });
    add(name, "qpoases_reliable_explicit", "warm", kind, [&] { return run_qpoases(e0, true, repeat); });
    for (int warm = 1; warm >= 0; --warm) {
      std::string mode = warm ? "warm" : "cold";
      add(name, "daqp_explicit", mode, kind, [&] { return run_daqp(e0, warm, {}, repeat); });
      if (kind == QUAD) add(name, "daqp_explicit_scaled", mode, kind, [&] { return run_daqp(es, warm, {}, repeat); });
      for (double ridge : {1e-8, 1e-6, 1e-4}) {
        char lab[64]; std::snprintf(lab, sizeof lab, "daqp_explicit_ridge%.0e", ridge);
        auto e = ex(ridge, kind == L1 ? ridge : 0);
        add(name, lab, mode, kind, [&] { return run_daqp(e, warm, {}, repeat); });
      }
      for (double ridge : {0.0, 1e-8, 1e-6, 1e-4}) {
        char lab[64]; std::snprintf(lab, sizeof lab, "daqp_soft_ridge%.0e", ridge);
        auto s = so(ridge);
        DaqpOpt o; o.soft = true;
        if (kind == QUAD) o.soft_rho = 1.0 / W_SLACK;
        else { o.soft_rho = 1e6; o.soft_w = RHO_L1; }  // L1 weight + negligible quadratic part (rho is reciprocal)
        add(name, lab, mode, kind, [&] { return run_daqp(s, warm, o, repeat); });
      }
    }
  }
  // Reference per (qp, tick): best objective over all methods of that qp.
  for (auto& row : rows) {
    double gap = 0, viol = 0;
    for (size_t k = 0; k < ticks.size(); ++k) {
      double best = 1e300;
      for (auto& o : rows) if (o.qp == row.qp) { double ob, v; judge(ticks[k], o.kind, o.r.sols[k].data(), ob, v); best = std::min(best, ob); }
      double ob, v; judge(ticks[k], row.kind, row.r.sols[k].data(), ob, v);
      gap = std::max(gap, (ob - best) / std::max(1.0, std::fabs(best))); viol = std::max(viol, v);
    }
    V it(row.r.iters.begin(), row.r.iters.end());
    std::printf("%s,%s,%s,%d,%d,%.2f,%.2f,%.2f,%.0f,%.1e,%.1e\n", row.qp.c_str(), row.method.c_str(), row.mode.c_str(), row.r.fails, row.r.prox,
                pct(row.r.times, 0.5), pct(row.r.times, 0.99), pct(row.r.times, 1.0), pct(it, 0.5), gap, viol);
  }
}
