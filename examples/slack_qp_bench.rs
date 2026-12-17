//! Two QPs per control tick of a 7-DoF arm (Franka Panda), one of them with
//! slack variables, and the ways to solve the slack QP fast with DAQP
//! (run with `--release`).
//!
//! ```text
//! cargo run --release --example slack_qp_bench [-- dump.bin]
//! ```
//!
//! Every tick (the arm follows a joint trajectory, so every matrix changes)
//! gives, with `x = q̈` (τ eliminated, n = 7):
//!
//! - `qp1` (no slack): end-effector 6-D acceleration task + posture
//!   (weight 1e-2) as cost, joint-limit CBF bounds of 4 joints as hard
//!   constraints (4 two-sided rows).
//! - `qp2` (slack): the level below in a hierarchy, HoQP style. Cost: the
//!   end-effector task only (`JᵀJ`, rank 6, ridge 1e-12, so `H` is only
//!   positive semidefinite), the 4 CBF rows stay hard, the torque limits
//!   `-τmax ≤ M q̈ + h ≤ τmax` are relaxed by one slack per joint
//!   (`w ≥ 0`, cost `½ W ‖w‖²`, W = 1): `x = [q̈; w]`, n = 14.
//! - `qp2l1`: as `qp2` but posture in the cost (H positive definite in q̈)
//!   and an exact (L1) penalty `ρ·Σw` on the slacks with no quadratic term
//!   (`H` is zero on the slack block).
//!
//! The ways to solve the slack QP with the crate's DAQP port (`daqp_rs`):
//!
//! - `explicit`: the 14-variable QP as it is (proximal iterations, since
//!   `H` is singular),
//! - `explicit_ridge`: a ridge `δ` on the q̈ block, so no proximal method,
//! - `soft`: the slacks eliminated (soft constraints, n = 7): the dual of a
//!   quadratic penalty `½W w²` on a row is `1/W` added to the diagonal of
//!   the row's `M Mᵀ` entry, which [`Daqp::set_soft`] does.
//!
//! The ingredients of every tick are written to the dump (if a path is
//! given) so that `native/slack_qp_bench.cpp` solves the same problems with
//! the C DAQP and qpOASES.

use std::io::Write;
use std::time::Instant;

use misa_wbc::daqp_rs::{Daqp, Exit, Settings};
use nalgebra::{DMatrix, DVector};

const TAU_MAX: [f64; 7] = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0];
const Q0: [f64; 7] = [0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8];
const HARD_JOINTS: [usize; 4] = [1, 3, 5, 6];
const N: usize = 7;

/// What one tick needs: `M`, `h`, `J`, the task target `b = a_ref - J̇v`,
/// the posture target and the CBF bounds on q̈.
pub struct Tick {
    m: DMatrix<f64>,
    h: DVector<f64>,
    j: DMatrix<f64>,
    b: DVector<f64>,
    p: DVector<f64>,
    lb: DVector<f64>,
    ub: DVector<f64>,
}

fn ticks(count: usize, amp: f64) -> Vec<Tick> {
    use misa_wbc::tasks;
    let path = format!("{}/examples/models/panda.urdf", env!("CARGO_MANIFEST_DIR"));
    let imported =
        misarta_formats::urdf::import(std::path::Path::new(&path)).expect("import panda.urdf");
    let (model, _vis, _col) =
        misarta::native::build_model(&imported.file).expect("build panda model");
    let ee = model
        .joints
        .iter()
        .position(|j| j.name == "panda_joint7")
        .expect("panda_joint7");
    let limits = tasks::JointLimitCbf {
        q_min: DVector::from_vec(vec![
            -2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671,
        ]),
        q_max: DVector::from_vec(vec![2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671]),
        v_max: DVector::from_vec(vec![2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]),
        a_max: DVector::from_vec(vec![15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]),
        alpha1: DVector::from_element(N, 10.0),
        alpha2: DVector::from_element(N, 10.0),
        alpha3: DVector::from_element(N, 20.0),
    };
    let dt = 0.01;
    (0..count)
        .map(|k| {
            let t = k as f64 * dt;
            let (mut q, mut v) = (vec![0.0; model.nq], vec![0.0; model.nv]);
            for i in 0..N {
                let (a, w, ph) = (0.35, 1.5 + 0.2 * i as f64, 0.7 * i as f64);
                q[i] = Q0[i] + a * (w * t + ph).sin();
                v[i] = a * w * (w * t + ph).cos();
            }
            let mf = misarta::crba::crba(&model, &q);
            let hf = misarta::rnea::nonlinear_effects(&model, &q, &v);
            let jf = misarta::jacobian::compute_joint_jacobian(&model, &q, ee);
            let djv = misarta::jacobian::compute_jacobian_dot_times_v(&model, &q, &v, ee);
            let qv = DVector::from_fn(N, |i, _| q[i]);
            let vv = DVector::from_fn(N, |i, _| v[i]);
            let s = 2.0 * std::f64::consts::PI * 0.8 * t;
            let a_ref = amp
                * DVector::from_vec(vec![
                    4.0 * (0.5 * s).sin(),
                    3.0 * (0.7 * s).cos(),
                    6.0 * (s + 0.3).sin(),
                    7.0 * s.sin(),
                    7.0 * (2.0 * s).sin(),
                    4.0 * (0.5 * s).cos(),
                ]);
            let cbf = tasks::joint_limit_cbf(
                &misa_wbc::Affine::new(DMatrix::identity(N, N), DVector::zeros(N)),
                &qv,
                &vv,
                &limits,
            );
            // Task::in_range gives D x ≤ f with rows [I; -I].
            let ub = DVector::from_fn(N, |i, _| cbf.f[i]);
            let lb = DVector::from_fn(N, |i, _| -cbf.f[N + i]);
            Tick {
                m: mf.view((0, 0), (N, N)).into_owned(),
                h: DVector::from_fn(N, |i, _| hf[i]),
                j: jf.view((0, 0), (6, N)).into_owned(),
                b: a_ref - DVector::from_column_slice(&djv.as_slice()[..6]),
                p: -(&qv - DVector::from_row_slice(&Q0)) * 25.0 - &vv * 10.0,
                lb,
                ub,
            }
        })
        .collect()
}

fn row_major(m: &DMatrix<f64>) -> Vec<f64> {
    m.transpose().as_slice().to_vec()
}

/// A dense QP `min ½xᵀHx + fᵀx, bl ≤ Ax ≤ bu` (row-major, as `Daqp`).
struct Qp {
    n: usize,
    m: usize,
    h: Vec<f64>,
    f: Vec<f64>,
    a: Vec<f64>,
    bu: Vec<f64>,
    bl: Vec<f64>,
    /// Rows `m_hard..` are soft (only for the `soft` formulation).
    soft_from: usize,
    soft_rho: f64,
}

const BIG: f64 = 1e30;

fn qp1(t: &Tick) -> Qp {
    let h = t.j.transpose() * &t.j + DMatrix::identity(N, N) * (1e-2 + 1e-6);
    let f = -(t.j.transpose() * &t.b) - &t.p * 1e-2;
    let mut a = DMatrix::zeros(4, N);
    let (mut bu, mut bl) = (vec![], vec![]);
    for (r, &i) in HARD_JOINTS.iter().enumerate() {
        a[(r, i)] = 1.0;
        bu.push(t.ub[i]);
        bl.push(t.lb[i]);
    }
    Qp {
        n: N,
        m: 4,
        h: row_major(&h),
        f: f.as_slice().to_vec(),
        a: row_major(&a),
        bu,
        bl,
        soft_from: 4,
        soft_rho: 0.0,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// HoQP style: quadratic slack penalty, H singular in q̈.
    Quad,
    /// Exact L1 slack penalty, H positive definite in q̈.
    L1,
}

/// Slack weight `W` (env `W_SLACK`, default 1).
fn w_slack() -> f64 {
    std::env::var("W_SLACK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0)
}
const RHO_L1: f64 = 10.0;

/// The q̈ block of the slack QP and its linear term.
fn qp2_core(t: &Tick, kind: Kind, ridge: f64) -> (DMatrix<f64>, DVector<f64>) {
    let mut h = t.j.transpose() * &t.j;
    let mut f = -(t.j.transpose() * &t.b);
    match kind {
        Kind::Quad => h += DMatrix::identity(N, N) * (1e-12 + ridge),
        Kind::L1 => {
            h += DMatrix::identity(N, N) * (1e-2 + 1e-6 + ridge);
            f -= &t.p * 1e-2;
        }
    }
    (h, f)
}

/// The slack QP with explicit slacks: x = [q̈; w], rows: 4 hard CBF,
/// 7 torque rows `-τmax - h - w ≤ M q̈ ≤ τmax - h + w` written as two
/// one-sided rows each (M q̈ - w ≤ τmax - h, M q̈ + w ≥ -τmax - h), w ≥ 0.
/// `scaled`: the slack variable is `√W·w`, so its Hessian block is `I`.
fn qp2_explicit(t: &Tick, kind: Kind, ridge: f64, slack_ridge: f64, scaled: bool) -> Qp {
    let c = if scaled { 1.0 / w_slack().sqrt() } else { 1.0 };
    let n = 2 * N;
    let (hv, fv) = qp2_core(t, kind, ridge);
    let mut h = DMatrix::zeros(n, n);
    h.view_mut((0, 0), (N, N)).copy_from(&hv);
    let mut f = DVector::zeros(n);
    f.rows_mut(0, N).copy_from(&fv);
    for i in 0..N {
        match kind {
            Kind::Quad => h[(N + i, N + i)] = if scaled { 1.0 } else { w_slack() } + slack_ridge,
            Kind::L1 => {
                h[(N + i, N + i)] = slack_ridge;
                f[N + i] = RHO_L1;
            }
        }
    }
    let m = 4 + 2 * N + N;
    let mut a = DMatrix::zeros(m, n);
    let (mut bu, mut bl) = (vec![0.0; m], vec![0.0; m]);
    for (r, &i) in HARD_JOINTS.iter().enumerate() {
        a[(r, i)] = 1.0;
        bu[r] = t.ub[i];
        bl[r] = t.lb[i];
    }
    for i in 0..N {
        let (ru, rl, rw) = (4 + i, 4 + N + i, 4 + 2 * N + i);
        for k in 0..N {
            a[(ru, k)] = t.m[(i, k)];
            a[(rl, k)] = t.m[(i, k)];
        }
        a[(ru, N + i)] = -c;
        bu[ru] = TAU_MAX[i] - t.h[i];
        bl[ru] = -BIG;
        a[(rl, N + i)] = c;
        bu[rl] = BIG;
        bl[rl] = -TAU_MAX[i] - t.h[i];
        a[(rw, N + i)] = 1.0;
        bu[rw] = BIG;
        bl[rw] = 0.0;
    }
    Qp {
        n,
        m,
        h: row_major(&h),
        f: f.as_slice().to_vec(),
        a: row_major(&a),
        bu,
        bl,
        soft_from: m,
        soft_rho: 0.0,
    }
}

/// The slack QP with the slacks eliminated: n = 7, 4 hard rows and 7 soft
/// two-sided torque rows with the reciprocal quadratic weight `1/W`.
fn qp2_soft(t: &Tick, kind: Kind, ridge: f64) -> Qp {
    let (hv, fv) = qp2_core(t, kind, ridge);
    let m = 4 + N;
    let mut a = DMatrix::zeros(m, N);
    let (mut bu, mut bl) = (vec![0.0; m], vec![0.0; m]);
    for (r, &i) in HARD_JOINTS.iter().enumerate() {
        a[(r, i)] = 1.0;
        bu[r] = t.ub[i];
        bl[r] = t.lb[i];
    }
    for i in 0..N {
        for k in 0..N {
            a[(4 + i, k)] = t.m[(i, k)];
        }
        bu[4 + i] = TAU_MAX[i] - t.h[i];
        bl[4 + i] = -TAU_MAX[i] - t.h[i];
    }
    let rho = match kind {
        Kind::Quad => 1.0 / w_slack(),
        Kind::L1 => 0.0, // set per variant (not supported by the port yet)
    };
    Qp {
        n: N,
        m,
        h: row_major(&hv),
        f: fv.as_slice().to_vec(),
        a: row_major(&a),
        bu,
        bl,
        soft_from: 4,
        soft_rho: rho,
    }
}

/// Objective of the original slack QP (q̈ part with the unridged H, plus
/// the slack penalty of the minimal slacks) and the largest violation of
/// the hard rows, for comparing formulations with different variables.
fn judge(t: &Tick, kind: Kind, qdd: &[f64]) -> (f64, f64) {
    let (hv, fv) = qp2_core(t, kind, 0.0);
    let x = DVector::from_column_slice(qdd);
    let mut obj = 0.5 * (x.transpose() * &hv * &x)[(0, 0)] + fv.dot(&x);
    let tau = &t.m * &x;
    for i in 0..N {
        let w = (tau[i] - (TAU_MAX[i] - t.h[i]))
            .max(-TAU_MAX[i] - t.h[i] - tau[i])
            .max(0.0);
        obj += match kind {
            Kind::Quad => 0.5 * w_slack() * w * w,
            Kind::L1 => RHO_L1 * w,
        };
    }
    let mut viol: f64 = 0.0;
    for &i in &HARD_JOINTS {
        viol = viol.max(qdd[i] - t.ub[i]).max(t.lb[i] - qdd[i]);
    }
    (obj, viol)
}

struct Run {
    times: Vec<f64>,
    fails: usize,
    sols: Vec<Vec<f64>>,
    prox: bool,
    iters: Vec<usize>,
}

fn run(qps: &[Qp], settings: &Settings, repeat: usize) -> Run {
    let mut best = vec![f64::INFINITY; qps.len()];
    let mut out = Run {
        times: vec![],
        fails: 0,
        sols: vec![],
        prox: false,
        iters: vec![],
    };
    for rep in 0..repeat {
        let mut d = Daqp::new(settings.clone());
        for (k, qp) in qps.iter().enumerate() {
            let t0 = Instant::now();
            let ok = if !d.is_ready() || d.n() != qp.n || d.m() != qp.m {
                let ok = d
                    .setup(qp.n, qp.m, &qp.h, &qp.f, &qp.a, &qp.bu, &qp.bl)
                    .is_ok();
                if ok && qp.soft_rho > 0.0 {
                    let rho: Vec<f64> = (0..qp.m)
                        .map(|i| if i >= qp.soft_from { qp.soft_rho } else { 0.0 })
                        .collect();
                    d.set_soft(&rho);
                }
                ok
            } else {
                d.update_matrices(&qp.h, &qp.a).is_ok()
                    && d.update_vectors(&qp.f, &qp.bu, &qp.bl).is_ok()
            };
            let exit = if ok { d.solve() } else { Exit::Infeasible };
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            best[k] = best[k].min(dt);
            if rep == 0 {
                if !exit.is_solved() {
                    out.fails += 1;
                }
                out.sols.push(d.x().to_vec());
                out.prox |= d.prox_eps() > 0.0;
                out.iters.push(d.stats().iterations);
            }
        }
    }
    out.times = best;
    out
}

fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let count: usize = std::env::var("TICKS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300);
    let amp: f64 = std::env::var("AMP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.0);
    let repeat: usize = std::env::var("BENCH_REPEAT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let data = ticks(count, amp);

    if let Some(path) = std::env::args().nth(1) {
        let mut buf: Vec<f64> = vec![count as f64];
        for t in &data {
            buf.extend(row_major(&t.m));
            buf.extend(t.h.iter());
            buf.extend(row_major(&t.j));
            buf.extend(t.b.iter());
            buf.extend(t.p.iter());
            buf.extend(t.lb.iter());
            buf.extend(t.ub.iter());
        }
        let bytes: Vec<u8> = buf.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        eprintln!("wrote {path}");
    }

    println!(
        "qp,method,fails,prox,med_us,p99_us,max_us,iters_med,obj_gap_max,hard_viol_max,slack_active_ticks"
    );
    let st = Settings::default();
    let qp1s: Vec<Qp> = data.iter().map(qp1).collect();
    let r = run(&qp1s, &st, repeat);
    report("qp1", "daqp_rs", &r, None, &data, Kind::Quad);

    for (kind, name) in [(Kind::Quad, "qp2"), (Kind::L1, "qp2l1")] {
        let mut runs: Vec<(String, Run, bool)> = vec![];
        let ex: Vec<Qp> = data
            .iter()
            .map(|t| qp2_explicit(t, kind, 0.0, 0.0, false))
            .collect();
        runs.push(("explicit".into(), run(&ex, &st, repeat), true));
        if kind == Kind::Quad {
            let ex: Vec<Qp> = data
                .iter()
                .map(|t| qp2_explicit(t, kind, 0.0, 0.0, true))
                .collect();
            runs.push(("explicit_scaled".into(), run(&ex, &st, repeat), true));
        }
        for ridge in [1e-8, 1e-6, 1e-4] {
            let sr = if kind == Kind::L1 { ridge } else { 0.0 };
            let ex: Vec<Qp> = data
                .iter()
                .map(|t| qp2_explicit(t, kind, ridge, sr, false))
                .collect();
            runs.push((
                format!("explicit_ridge{ridge:e}"),
                run(&ex, &st, repeat),
                true,
            ));
        }
        if kind == Kind::Quad {
            for ridge in [0.0, 1e-8, 1e-6, 1e-4] {
                let sq: Vec<Qp> = data.iter().map(|t| qp2_soft(t, kind, ridge)).collect();
                runs.push((format!("soft_ridge{ridge:e}"), run(&sq, &st, repeat), false));
            }
        }
        // Reference objective per tick: best over all methods.
        let objs: Vec<Vec<f64>> = runs
            .iter()
            .map(|(_, r, _)| {
                r.sols
                    .iter()
                    .zip(&data)
                    .map(|(x, t)| judge(t, kind, &x[..N]).0)
                    .collect()
            })
            .collect();
        let best: Vec<f64> = (0..data.len())
            .map(|k| objs.iter().map(|o| o[k]).fold(f64::INFINITY, f64::min))
            .collect();
        for (label, r, _) in &runs {
            report(
                name,
                &format!("daqp_rs_{label}"),
                r,
                Some(&best),
                &data,
                kind,
            );
        }
    }
}

fn report(qp: &str, method: &str, r: &Run, best: Option<&[f64]>, data: &[Tick], kind: Kind) {
    let mut gap: f64 = 0.0;
    let mut viol: f64 = 0.0;
    let mut active = 0;
    if let Some(best) = best {
        for (k, (x, t)) in r.sols.iter().zip(data).enumerate() {
            let (o, v) = judge(t, kind, &x[..N]);
            gap = gap.max((o - best[k]) / best[k].abs().max(1.0));
            viol = viol.max(v);
            let tau = &t.m * DVector::from_column_slice(&x[..N]);
            if (0..N).any(|i| {
                tau[i] > TAU_MAX[i] - t.h[i] + 1e-6 || tau[i] < -TAU_MAX[i] - t.h[i] - 1e-6
            }) {
                active += 1;
            }
        }
    }
    let mut it: Vec<f64> = r.iters.iter().map(|&i| i as f64).collect();
    if it.is_empty() {
        it.push(0.0);
    }
    println!(
        "{qp},{method},{},{},{:.2},{:.2},{:.2},{},{:.1e},{:.1e},{active}",
        r.fails,
        r.prox as u8,
        pct(&r.times, 0.5),
        pct(&r.times, 0.99),
        pct(&r.times, 1.0),
        pct(&it, 0.5),
        gap,
        viol
    );
}
