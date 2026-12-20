//! Every QP backend on the same robot-shaped QP sequences (run with `--release`).
//!
//! ```text
//! bash native/setup.sh
//! cargo run --release --example solver_bench --features native-all [-- out.csv]
//! SOLVERS=qpoases,daqp,proxqp SCENARIOS=wbc_ref,mpc_N32 cargo run --release --example solver_bench --features native-all
//! ```
//!
//! Scenarios (each a sequence of QPs, generated once and handed to every
//! backend unchanged, so all backends solve exactly the same problems):
//!
//! - `wbc_ref`: Go2-scale whole-body control tick (n = 42), explicit
//!   formulation `x = [q̈; f; τ]`. The equation of motion is a hard
//!   equality, torque box and friction pyramids hard inequalities; contact
//!   no-motion (weight 1e2), base acceleration and force distribution
//!   (1) and a regulariser (1e-3) form the cost. Only the references drift: `H` and the constraint
//!   matrices are constant (the qpOASES/DAQP hot-start use case).
//! - `wbc_full`: the same, but `M`, `h` and the contact Jacobian also drift
//!   every tick, as they do on a moving robot: every matrix changes.
//! - `mpc_N{16,32,64}`: condensed linear-inverted-pendulum ZMP MPC
//!   (two axes, horizon N, 50 ms), ZMP box and CoM-velocity limits, walking
//!   references, closed loop. `H` and the constraint matrix are constant,
//!   the initial state and references change.
//! - `panda_ref` / `panda_full`: Franka Panda arm WBC (real URDF through
//!   misarta, arm joints 1-7), explicit `x = [q̈; τ]` (n = 14): equation
//!   of motion (hard equality), torque limits and joint position /
//!   velocity / acceleration limits (CBF) as hard inequalities (28 rows);
//!   cost = end-effector 6-D acceleration + posture PD + torque
//!   regulariser. The end-effector reference is aggressive enough that
//!   limits become active on part of the ticks. `_ref`: the arm stays at
//!   one pose (matrices constant, references drift); `_full`: the arm
//!   moves along a joint trajectory (every matrix changes every tick).
//!   `panda_acc_ref` / `panda_acc_full`: the same with τ eliminated
//!   (`Formulation::AccelSpace`, x = q̈, n = 7, inequalities only).
//!   `ACTIVE_STATS=1` prints how many inequalities the reference solution
//!   has active.
//! - `real_noslack` / `real_slack` (only with `REAL_QP=path`): QPs
//!   recorded on a real 7-DoF arm (300 ticks each, inequalities only;
//!   `real_slack` adds 14 L1-penalised slack variables, weight 1e7).
//! - `rand_n{10,40,160}`: random dense strictly convex QPs (cold only),
//!   for scaling.
//! - `ocp_N{16,32,64}`: the same LIP-ZMP MPC **uncondensed** (state
//!   [c, ċ] per axis, ZMP input), solved through `ocp::solve_ocp(_warm)`:
//!   HPIPM, DAQP (`daqp_multistage`) and the crate's DAQP port
//!   (`daqp_rs`, `daqp_rs_block`: `daqp_ocp`, a least-distance problem from
//!   a Riccati recursion) by structure-exploiting solvers, every other
//!   backend on the stage-ordered QP (`piqp_multistage` finds its block
//!   structure; `daqp_qp` is DAQP's dense solver on that QP). Judged by
//!   the rollout of the controls (constraint violation and objective gap
//!   to the reference, both 1e-6), not by `qp_check`.
//! - `ocp_ltv_N{16,32,64}`: the same OCP with a sampling time that varies
//!   per stage and tick (±2 %), so that A and B change every call.
//!
//! `daqp_rs` is misa-qp's Rust port of DAQP's dense core (through
//! `misa_qp::DenseQp`, which also merges box rows given as two one-sided
//! rows into one two-sided row) and
//! `daqp_rs_block` the same with block exchanges; with `BLOCK_STATS=1` their
//! iteration counters and time split are printed for the warm runs.
//! `daqp_rs_fixed` / `daqp_rs_block_fixed` also promise fixed matrices to
//! the workspace (`QpWorkspace::set_matrices_fixed`) in the scenarios where
//! the matrices never change; `MISA_DAQP_RS_GRAM=0` turns off the port's
//! cache of `M Mᵀ` columns. `daqp_rs_fixed_shift` /
//! `daqp_rs_block_fixed_shift` additionally declare the MPC's stage
//! structure (`QpWorkspace::set_stage_shift`), so each warm solve starts
//! from the previous working set moved one stage forward.
//!
//! `qpswift` (feature `qpswift`, GPL-3.0, not in `native-all`) is a sparse
//! interior point with no warm start: its warm mode only reuses the AMD
//! ordering of the KKT matrix.
//!
//! `elastiqp_rs` is the crate's Rust port of ElastiQP (`misa_qp::elastiqp`),
//! with the native `elastiqp` backend's contract (ℓ1-elastic inequalities,
//! penalty `MISA_ELASTIQP_PENALTY`).
//!
//! `BENCH_REPEAT=k` runs every sequence k times and keeps the smallest time
//! of each solve (filters the noise of a shared machine); `OCP_TRACE=1`
//! prints every warm OCP solve with its diagnostics.
//!
//! Per scenario × backend × mode (cold = no workspace, warm = one
//! persistent [`QpWorkspace`] across the sequence; each stops after
//! `BENCH_BUDGET_S` seconds, default 10, so `ok` is out of the solves
//! actually run) it reports the success
//! rate (status `Optimal` **and** the independent `qp_check` residuals
//! within 1e-5), wall-clock time per solve (median / p99 / max, the whole
//! `solve_qp` call including data conversion, but not the acceptance check), median iterations, and the
//! largest deviation of `x` from the reference backend (qpOASES when built,
//! else Clarabel, else ActiveSet; for the OCPs PIQP sparse, else HPIPM). Native libraries are built with generic
//! (not hardware-tuned) settings; see `native/README.md`.

use std::time::Instant;

use misa_wbc::ocp::{self, OcpProblem, OcpStage};
use misa_wbc::qp::{
    QpConfig, QpSolution, QpSolver, QpStatus, QpWorkspace, StageShift, solve_qp, solve_qp_warm,
};
use misa_wbc::{Dynamics, Formulation, Task, qp_check, tasks};
use nalgebra::{DMatrix, DVector};

// ─── Problem container ──────────────────────────────────────────────────────

#[derive(Clone)]
struct Qp {
    h: DMatrix<f64>,
    c: DVector<f64>,
    ae: Option<DMatrix<f64>>,
    be: Option<DVector<f64>>,
    ai: Option<DMatrix<f64>>,
    bi: Option<DVector<f64>>,
}

impl Qp {
    fn solve(&self, cfg: &QpConfig, ws: Option<&mut QpWorkspace>) -> QpSolution {
        match ws {
            Some(ws) => solve_qp_warm(
                &self.h,
                &self.c,
                self.ae.as_ref(),
                self.be.as_ref(),
                self.ai.as_ref(),
                self.bi.as_ref(),
                None,
                cfg,
                ws,
            ),
            None => solve_qp(
                &self.h,
                &self.c,
                self.ae.as_ref(),
                self.be.as_ref(),
                self.ai.as_ref(),
                self.bi.as_ref(),
                None,
                cfg,
            ),
        }
    }
    fn accepted(&self, s: &QpSolution) -> bool {
        s.status == QpStatus::Optimal
            && qp_check::check(
                &self.h,
                &self.c,
                self.ae.as_ref().zip(self.be.as_ref()),
                self.ai.as_ref().zip(self.bi.as_ref()),
                s,
            )
            .accepted(ACCEPT_TOL)
    }
    fn dims(&self) -> (usize, usize, usize) {
        (
            self.h.nrows(),
            self.ae.as_ref().map_or(0, |a| a.nrows()),
            self.ai.as_ref().map_or(0, |a| a.nrows()),
        )
    }
}

struct Scenario {
    name: String,
    seq: Vec<Qp>,
    /// Uncondensed OCP sequence (then `seq` is empty): solved through
    /// `ocp::solve_ocp(_warm)`, judged on the controls against the reference.
    ocp: Vec<OcpProblem>,
    warm: bool,
    /// Stage structure of the inequality rows (receding-horizon QPs), for
    /// the `_shift` variants.
    stages: Option<StageShift>,
}

impl Scenario {
    fn qp(name: String, seq: Vec<Qp>, warm: bool) -> Self {
        Self {
            name,
            seq,
            ocp: Vec::new(),
            warm,
            stages: None,
        }
    }
    fn len(&self) -> usize {
        self.seq.len().max(self.ocp.len())
    }
    fn dims(&self) -> (usize, usize, usize) {
        match self.seq.first() {
            Some(q) => q.dims(),
            None => {
                let q = ocp::to_qp(&self.ocp[0]);
                (q.h.nrows(), q.a_eq.nrows(), q.a_iq.nrows())
            }
        }
    }
}

/// OCP controls are accepted when their rollout violates no constraint by
/// more than this and their objective is within this (relative) of the
/// reference's: the multistage solvers return no full KKT point for
/// `qp_check`, and controls themselves are only as close as the solvers'
/// stopping tolerances allow.
const OCP_ACCEPT_TOL: f64 = 1e-6;

/// (largest constraint violation, objective) of controls `u` on `p`.
fn ocp_eval(p: &OcpProblem, u: &DVector<f64>) -> (f64, f64) {
    let nu = p.stages[0].r.len();
    let mut x = p.initial.clone();
    let (mut viol, mut obj) = (0.0_f64, 0.0);
    for (k, s) in p.stages.iter().enumerate() {
        let uk = u.rows(k * nu, nu).into_owned();
        obj += 0.5 * x.dot(&(&s.q_matrix * &x))
            + 0.5 * uk.dot(&(&s.r_matrix * &uk))
            + uk.dot(&(&s.s_matrix * &x))
            + s.q.dot(&x)
            + s.r.dot(&uk)
            + s.constant;
        let g = &s.c * &x + &s.d * &uk;
        for j in 0..g.len() {
            viol = viol.max(g[j] - s.upper[j]).max(s.lower[j] - g[j]);
        }
        x = &s.a * &x + &s.b * &uk + &s.bias;
    }
    (viol, obj)
}

fn ocp_accepted(p: &OcpProblem, status: QpStatus, u: &DVector<f64>, u_ref: &DVector<f64>) -> bool {
    if status != QpStatus::Optimal || !u.iter().all(|v| v.is_finite()) {
        return false;
    }
    let (viol, obj) = ocp_eval(p, u);
    let (_, obj_ref) = ocp_eval(p, u_ref);
    viol <= OCP_ACCEPT_TOL && obj <= obj_ref + OCP_ACCEPT_TOL * obj_ref.abs().max(1.0)
}

const ACCEPT_TOL: f64 = 1e-5;

fn config(solver: QpSolver) -> QpConfig {
    QpConfig {
        solver,
        max_iters: 10_000,
        feasibility_tol: 1e-7,
        optimality_tol: 1e-7,
        ..Default::default()
    }
}

// ─── WBC scenario (Go2-scale) ───────────────────────────────────────────────

const NV: usize = 18;
const NA: usize = 12;
const NC: usize = 4;
const NF: usize = 3 * NC;
const MU: f64 = 0.6;
const TAU_MAX: f64 = 23.7;
const TOTAL_MASS: f64 = 15.0;

/// Go2-plausible `M`, `h`, `Jc`, `J̇v` (as in `formulation_bench`),
/// perturbed by `s` to mimic a configuration that moves between ticks.
fn go2_like_system(s: f64) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>, DVector<f64>) {
    let mut mass = DMatrix::zeros(NV, NV);
    for i in 0..3 {
        mass[(i, i)] = TOTAL_MASS;
    }
    for (i, inertia) in [(3, 0.36), (4, 0.45), (5, 0.20)] {
        mass[(i, i)] = inertia;
    }
    for j in 0..NA {
        mass[(6 + j, 6 + j)] = 0.06 + 0.02 * ((j % 3) as f64);
    }
    let l = DMatrix::from_fn(NV, 4, |i, j| {
        0.08 * ((i * 7 + j * 3) as f64 * 0.41 + 0.3 * s).sin()
    });
    mass += &l * l.transpose();

    let mut h = DVector::zeros(NV);
    h[2] = TOTAL_MASS * 9.81;
    for j in 0..NA {
        h[6 + j] = 0.4 * ((j as f64) * 0.9 + s).sin();
    }
    let feet = [
        (0.19, -0.14, -0.30),
        (0.19, 0.14, -0.30),
        (-0.19, -0.14, -0.30),
        (-0.19, 0.14, -0.30),
    ];
    let mut jc = DMatrix::zeros(NF, NV);
    for (c, &(px, py, pz)) in feet.iter().enumerate() {
        let (px, pz) = (px + 0.02 * (s + c as f64).sin(), pz + 0.01 * s.cos());
        let r = 3 * c;
        for i in 0..3 {
            jc[(r + i, i)] = 1.0;
        }
        #[rustfmt::skip]
        let skew = [
            [0.0, -pz,  py],
            [ pz, 0.0, -px],
            [-py,  px, 0.0],
        ];
        for i in 0..3 {
            for k in 0..3 {
                jc[(r + i, 3 + k)] = -skew[i][k];
                jc[(r + i, 6 + 3 * c + k)] = 0.25 * ((i * 3 + k + c) as f64 * 0.7 + 0.2 * s).cos();
            }
        }
    }
    let dj_v = DVector::from_fn(NF, |i, _| 0.05 * ((i as f64) * 1.3 + s).sin());
    (mass, h, jc, dj_v)
}

/// QPs recorded on a real robot (`REAL_QP=path`, written by a converter
/// from the recording): blocks of `<kind> n mi`, then H (column-major), c,
/// Ai (column-major) and bi, one line each. Each kind becomes a scenario
/// `real_<kind>` in recording order.
fn real_qp_sequences(path: &str) -> Vec<(String, Vec<Qp>)> {
    let text = std::fs::read_to_string(path).expect("REAL_QP: cannot read file");
    let mut lines = text.lines();
    let mut out: Vec<(String, Vec<Qp>)> = Vec::new();
    let nums = |l: Option<&str>| -> Vec<f64> {
        l.expect("REAL_QP: truncated block")
            .split_whitespace()
            .map(|v| v.parse().expect("REAL_QP: bad number"))
            .collect()
    };
    while let Some(head) = lines.next() {
        if head.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = head.split_whitespace().collect();
        let (kind, n, mi): (&str, usize, usize) =
            (f[0], f[1].parse().unwrap(), f[2].parse().unwrap());
        let (h, c, ai, bi) = (
            nums(lines.next()),
            nums(lines.next()),
            nums(lines.next()),
            nums(lines.next()),
        );
        let qp = Qp {
            h: DMatrix::from_column_slice(n, n, &h),
            c: DVector::from_vec(c),
            ae: None,
            be: None,
            ai: Some(DMatrix::from_column_slice(mi, n, &ai)),
            bi: Some(DVector::from_vec(bi)),
        };
        let name = format!("real_{kind}");
        match out.iter_mut().find(|(k, _)| *k == name) {
            Some((_, seq)) => seq.push(qp),
            None => out.push((name, vec![qp])),
        }
    }
    out
}

fn wbc_tick(tick: usize, matrices_move: bool) -> Qp {
    let phase = tick as f64 * 0.05;
    let s = if matrices_move { phase } else { 0.0 };
    let (mass, h_dyn, jc, dj_v) = go2_like_system(s);
    let d = Dynamics::new(Formulation::Explicit, &mass, &h_dyn, &jc, NA);
    let f = d.forces();

    // Hard level: equation of motion + contact no-motion (equalities),
    // torque limits + friction pyramids (inequalities).
    let mut hard =
        d.dynamics_task().unwrap() + tasks::box_bound(d.tau(), &DVector::from_element(NA, TAU_MAX));
    for c in 0..NC {
        let mut sel = DMatrix::zeros(3, NF);
        for i in 0..3 {
            sel[(i, 3 * c + i)] = 1.0;
        }
        hard = hard + tasks::friction_pyramid(&(&sel * &f), MU);
    }

    // Soft levels: base acceleration + force distribution, then regulariser.
    let mut j_base = DMatrix::zeros(3, NV);
    for i in 0..3 {
        j_base[(i, i)] = 1.0;
    }
    let base_ref = DVector::from_fn(3, |i, _| 6.0 * (phase + i as f64 * 0.9).sin());
    let mut f_nom = DVector::zeros(NF);
    for c in 0..NC {
        let shift = 0.8 * (phase + c as f64 * std::f64::consts::FRAC_PI_2).sin();
        f_nom[3 * c + 2] = TOTAL_MASS * 9.81 / NC as f64 * (1.0 + shift);
    }
    let contact = tasks::zero_contact_acceleration(d.qddot(), &jc, &dj_v);
    let track = tasks::cartesian_acceleration(d.qddot(), &j_base, &base_ref, &DVector::zeros(3))
        + tasks::regularize(&f, &f_nom);
    let reg =
        tasks::track(d.qddot(), &DVector::zeros(NV)) + tasks::track(d.tau(), &DVector::zeros(NA));

    let n = d.layout().n_decision();
    let mut h = DMatrix::<f64>::identity(n, n) * 1e-6;
    let mut c = DVector::zeros(n);
    for (t, w) in [(&contact, 1e2), (&track, 1.0), (&reg, 1e-3)] {
        h += w * t.a.transpose() * &t.a;
        c -= w * t.a.transpose() * &t.b;
    }
    let Task { a, b, d: dm, f: fv } = hard;
    Qp {
        h,
        c,
        ae: Some(a),
        be: Some(b),
        ai: Some(dm),
        bi: Some(fv),
    }
}

// ─── Panda arm WBC scenario (real 7-DoF model) ──────────────────────────────

/// Franka Panda torque limits (arm joints 1-7).
const PANDA_TAU_MAX: [f64; 7] = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0];
/// Ready pose.
const PANDA_Q0: [f64; 7] = [0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8];

/// One Panda WBC tick per element: the real URDF (misarta CRBA / RNEA /
/// Jacobian), arm joints 1-7 (fingers held at rest and dropped).
///
/// Hard: equation of motion (Explicit only), torque limits and joint
/// position / velocity / acceleration limits (exponential CBF,
/// `tasks::joint_limit_cbf`). Cost: end-effector 6-D acceleration
/// (weight 1), joint-space posture PD (1e-2), torque regulariser (1e-4).
/// The end-effector reference sweeps a figure-eight hard enough that the
/// wrist torque limits and the acceleration box become active on part
/// of the ticks.
///
/// `moving = false`: the arm stays at the ready pose, so `M`, `h`, `J`,
/// `J̇v` (all matrices) are constant and only the references change.
/// `moving = true`: the arm follows a joint trajectory, every matrix
/// changes every tick.
fn panda_sequence(formulation: Formulation, moving: bool, ticks: usize) -> Vec<Qp> {
    let path = format!("{}/examples/models/panda.urdf", env!("CARGO_MANIFEST_DIR"));
    let imported =
        misarta_formats::urdf::import(std::path::Path::new(&path)).expect("import panda.urdf");
    let (model, _vis, _col) =
        misarta::native::build_model(&imported.file).expect("build panda model");
    let ee_idx = model
        .joints
        .iter()
        .position(|j| j.name == "panda_joint7")
        .expect("panda_joint7 in model");
    let (nv, n) = (model.nv, 7);
    let limits = tasks::JointLimitCbf {
        q_min: DVector::from_vec(vec![
            -2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671,
        ]),
        q_max: DVector::from_vec(vec![2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671]),
        v_max: DVector::from_vec(vec![2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]),
        a_max: DVector::from_vec(vec![15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]),
        alpha1: DVector::from_element(n, 10.0),
        alpha2: DVector::from_element(n, 10.0),
        alpha3: DVector::from_element(n, 20.0),
    };
    let tau_max = DVector::from_row_slice(&PANDA_TAU_MAX);
    let q0 = DVector::from_row_slice(&PANDA_Q0);
    let dt = 0.01; // 100 Hz trajectory sampling (sequence spans ticks·dt s)

    (0..ticks)
        .map(|k| {
            let t = k as f64 * dt;
            // Joint trajectory: q0 + A sin(ω t + φ_i)
            let (mut q, mut v) = (vec![0.0; model.nq], vec![0.0; nv]);
            for i in 0..n {
                let (a, w, ph) = (0.35, 1.5 + 0.2 * i as f64, 0.7 * i as f64);
                q[i] = PANDA_Q0[i] + if moving { a * (w * t + ph).sin() } else { 0.0 };
                v[i] = if moving {
                    a * w * (w * t + ph).cos()
                } else {
                    0.3 * ((i as f64) * 0.8).sin()
                };
            }
            let mass_full = misarta::crba::crba(&model, &q);
            let h_full = misarta::rnea::nonlinear_effects(&model, &q, &v);
            let j_full = misarta::jacobian::compute_joint_jacobian(&model, &q, ee_idx);
            let dj_v6 = misarta::jacobian::compute_jacobian_dot_times_v(&model, &q, &v, ee_idx);
            let mass = mass_full.view((0, 0), (n, n)).into_owned();
            let h_dyn = DVector::from_fn(n, |i, _| h_full[i]);
            let j_ee = j_full.view((0, 0), (6, n)).into_owned();
            let dj_v = DVector::from_column_slice(dj_v6.as_slice());
            let qv = DVector::from_fn(n, |i, _| q[i]);
            let vv = DVector::from_fn(n, |i, _| v[i]);

            let jc = DMatrix::<f64>::zeros(0, n);
            let d = Dynamics::new(formulation, &mass, &h_dyn, &jc, n);
            let mut hard = tasks::box_bound(d.tau(), &tau_max)
                + tasks::joint_limit_cbf(d.qddot(), &qv, &vv, &limits);
            if let Some(eom) = d.dynamics_task() {
                hard = eom + hard;
            }

            // EE acceleration reference: figure-eight in the plane plus a
            // wrist rotation, amplitudes chosen to hit the limits at times.
            let s = 2.0 * std::f64::consts::PI * 0.8 * t;
            let a_ref = 2.0
                * DVector::from_vec(vec![
                    4.0 * (0.5 * s).sin(),
                    3.0 * (0.7 * s).cos(),
                    6.0 * (s + 0.3).sin(),
                    7.0 * s.sin(),
                    7.0 * (2.0 * s).sin(),
                    4.0 * (0.5 * s).cos(),
                ]);
            let ee = tasks::cartesian_acceleration(d.qddot(), &j_ee, &dj_v, &a_ref);
            let posture_ref = -(&qv - &q0) * 25.0 - &vv * 10.0;
            let posture = tasks::track(d.qddot(), &posture_ref);
            let treg = tasks::track(d.tau(), &DVector::zeros(n));

            let nx = d.layout().n_decision();
            let mut h = DMatrix::<f64>::identity(nx, nx) * 1e-6;
            let mut c = DVector::zeros(nx);
            for (t, w) in [(&ee, 1.0), (&posture, 1e-2), (&treg, 1e-4)] {
                h += w * t.a.transpose() * &t.a;
                c -= w * t.a.transpose() * &t.b;
            }
            let Task { a, b, d: dm, f: fv } = hard;
            let (ae, be) = if a.nrows() > 0 {
                (Some(a), Some(b))
            } else {
                (None, None)
            };
            Qp {
                h,
                c,
                ae,
                be,
                ai: Some(dm),
                bi: Some(fv),
            }
        })
        .collect()
}

// ─── MPC scenario (condensed LIP ZMP preview) ───────────────────────────────

struct Lip {
    a: [[f64; 2]; 2],
    b: [f64; 2],
}

fn lip(dt: f64) -> Lip {
    let w = (9.81_f64 / 0.8).sqrt();
    let (ch, sh) = ((w * dt).cosh(), (w * dt).sinh());
    Lip {
        a: [[ch, sh / w], [w * sh, ch]],
        b: [1.0 - ch, -w * sh],
    }
}

/// Footstep ZMP reference (x forward, y lateral) at time `t`.
fn zmp_ref(t: f64) -> [f64; 2] {
    let step = 0.4;
    let k = (t / step).floor();
    if k < 2.0 {
        return [0.0, 0.0];
    }
    let side = if (k as i64) % 2 == 0 { 0.1 } else { -0.1 };
    [0.1 * (k - 1.0), side]
}

/// Condensed matrices for horizon `n_h`: per axis, predicted CoM position
/// and velocity are `Px·x0 + Pu·u`, `Vx·x0 + Vu·u`.
struct Condensed {
    n_h: usize,
    px: DMatrix<f64>,
    pu: DMatrix<f64>,
    vx: DMatrix<f64>,
    vu: DMatrix<f64>,
}

fn condense(m: &Lip, n_h: usize) -> Condensed {
    let mut px = DMatrix::zeros(n_h, 2);
    let mut vx = DMatrix::zeros(n_h, 2);
    let mut pu = DMatrix::zeros(n_h, n_h);
    let mut vu = DMatrix::zeros(n_h, n_h);
    // powers of A applied to unit vectors
    let mut ak = [[1.0, 0.0], [0.0, 1.0]];
    let mut ab: Vec<[f64; 2]> = Vec::new(); // A^j B
    let mut cur = m.b;
    for k in 0..n_h {
        ak = mul(&m.a, &ak);
        px[(k, 0)] = ak[0][0];
        px[(k, 1)] = ak[0][1];
        vx[(k, 0)] = ak[1][0];
        vx[(k, 1)] = ak[1][1];
        ab.push(cur);
        cur = [
            m.a[0][0] * cur[0] + m.a[0][1] * cur[1],
            m.a[1][0] * cur[0] + m.a[1][1] * cur[1],
        ];
    }
    for k in 0..n_h {
        for j in 0..=k {
            pu[(k, j)] = ab[k - j][0];
            vu[(k, j)] = ab[k - j][1];
        }
    }
    Condensed {
        n_h,
        px,
        pu,
        vx,
        vu,
    }
}

fn mul(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let mut r = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    r
}

const MPC_DT: f64 = 0.05;
const ZMP_HALF: f64 = 0.05;
const VEL_MAX: f64 = 0.8;

/// QP over u = [u_x; u_y] (ZMP per node) for state x0 = [[c, ċ]; 2] at time t.
fn mpc_qp(cd: &Condensed, x0: &[[f64; 2]; 2], t: f64) -> Qp {
    let nh = cd.n_h;
    let n = 2 * nh;
    let (q, r, rd) = (1.0, 1e-2, 1e-1);
    let mut h = DMatrix::zeros(n, n);
    let mut c = DVector::zeros(n);
    let mut ai = DMatrix::zeros(4 * n, n);
    let mut bi = DVector::zeros(4 * n);
    // first-difference operator for ΔU
    let mut dmat = DMatrix::<f64>::identity(nh, nh);
    for k in 1..nh {
        dmat[(k, k - 1)] = -1.0;
    }
    let hax = q * cd.pu.transpose() * &cd.pu
        + r * DMatrix::<f64>::identity(nh, nh)
        + rd * dmat.transpose() * &dmat;
    for axis in 0..2 {
        let o = axis * nh;
        h.view_mut((o, o), (nh, nh)).copy_from(&hax);
        let x = DVector::from_vec(x0[axis].to_vec());
        let free_p = &cd.px * &x;
        let free_v = &cd.vx * &x;
        let pref = DVector::from_fn(nh, |k, _| zmp_ref(t + (k + 1) as f64 * MPC_DT)[axis]);
        // cost q|Pu u + Px x0 - pref|² + r|u - pref|² + rd|D u - e0 u_prev|² (u_prev ≈ pref_0)
        let mut e0 = DVector::zeros(nh);
        e0[0] = zmp_ref(t)[axis];
        let ca =
            q * cd.pu.transpose() * (&free_p - &pref) - r * &pref - rd * dmat.transpose() * &e0;
        c.rows_mut(o, nh).copy_from(&ca);
        // ZMP box around the reference:  u ≤ pref + d,  -u ≤ -(pref - d)
        for k in 0..nh {
            let row = 4 * o + 4 * k;
            ai[(row, o + k)] = 1.0;
            bi[row] = pref[k] + ZMP_HALF;
            ai[(row + 1, o + k)] = -1.0;
            bi[row + 1] = -(pref[k] - ZMP_HALF);
            // CoM velocity limits:  ±(Vu u + Vx x0) ≤ VEL_MAX
            for j in 0..nh {
                ai[(row + 2, o + j)] = cd.vu[(k, j)];
                ai[(row + 3, o + j)] = -cd.vu[(k, j)];
            }
            bi[row + 2] = VEL_MAX - free_v[k];
            bi[row + 3] = VEL_MAX + free_v[k];
        }
    }
    Qp {
        h,
        c,
        ae: None,
        be: None,
        ai: Some(ai),
        bi: Some(bi),
    }
}

/// Closed-loop rollout with `reference` applying u0; returns the QP sequence.
fn mpc_sequence(n_h: usize, ticks: usize, reference: QpSolver) -> Vec<Qp> {
    let m = lip(MPC_DT);
    let cd = condense(&m, n_h);
    let mut x = [[0.0, 0.0], [0.0, 0.0]];
    let cfg = config(reference);
    let mut seq = Vec::with_capacity(ticks);
    for tick in 0..ticks {
        let t = tick as f64 * MPC_DT;
        let qp = mpc_qp(&cd, &x, t);
        let s = qp.solve(&cfg, None);
        for axis in 0..2 {
            let u = s.x[axis * n_h];
            let xa = x[axis];
            x[axis] = [
                m.a[0][0] * xa[0] + m.a[0][1] * xa[1] + m.b[0] * u,
                m.a[1][0] * xa[0] + m.a[1][1] * xa[1] + m.b[1] * u,
            ];
        }
        seq.push(qp);
    }
    seq
}

// ─── Uncondensed MPC (OCP form) ─────────────────────────────────────────────

/// The LIP-ZMP MPC as an OCP: state [c_x, ċ_x, c_y, ċ_y], input ZMP
/// [p_x, p_y]; stage k costs q|c_k − p_ref|² + r|u_k − p_ref|², ZMP box
/// around the reference and CoM-velocity limits on x_k. Time-invariant
/// matrices; the references, bounds and x_0 move. With `ltv = Some(tick)`
/// the sampling time of every stage varies by ±2 % from tick to tick, so
/// A and B change every call (as in a linearised, time-varying MPC).
fn ocp_problem(n_h: usize, x0: &DVector<f64>, t: f64, ltv: Option<usize>) -> OcpProblem {
    let (q, r) = (1.0, 1e-2);
    let ab = |k: usize| {
        let dt = match ltv {
            Some(tick) => MPC_DT * (1.0 + 0.02 * ((tick * 7 + k * 3) as f64 * 0.37).sin()),
            None => MPC_DT,
        };
        let m = lip(dt);
        let mut a = DMatrix::zeros(4, 4);
        let mut b = DMatrix::zeros(4, 2);
        for axis in 0..2 {
            let o = 2 * axis;
            for i in 0..2 {
                for j in 0..2 {
                    a[(o + i, o + j)] = m.a[i][j];
                }
                b[(o + i, axis)] = m.b[i];
            }
        }
        (a, b)
    };
    let q_matrix = DMatrix::from_diagonal(&DVector::from_vec(vec![q, 0., q, 0.]));
    let mut c = DMatrix::zeros(4, 4);
    c[(2, 1)] = 1.0;
    c[(3, 3)] = 1.0;
    let mut d = DMatrix::zeros(4, 2);
    d[(0, 0)] = 1.0;
    d[(1, 1)] = 1.0;
    let stages = (0..n_h)
        .map(|k| {
            let pref = zmp_ref(t + k as f64 * MPC_DT);
            let (a, b) = ab(k);
            OcpStage {
                a,
                b,
                bias: DVector::zeros(4),
                q_matrix: q_matrix.clone(),
                r_matrix: DMatrix::identity(2, 2) * r,
                s_matrix: DMatrix::zeros(2, 4),
                q: DVector::from_vec(vec![-q * pref[0], 0., -q * pref[1], 0.]),
                r: DVector::from_vec(vec![-r * pref[0], -r * pref[1]]),
                c: c.clone(),
                d: d.clone(),
                lower: DVector::from_vec(vec![
                    pref[0] - ZMP_HALF,
                    pref[1] - ZMP_HALF,
                    -VEL_MAX,
                    -VEL_MAX,
                ]),
                upper: DVector::from_vec(vec![
                    pref[0] + ZMP_HALF,
                    pref[1] + ZMP_HALF,
                    VEL_MAX,
                    VEL_MAX,
                ]),
                constant: 0.,
            }
        })
        .collect();
    OcpProblem {
        initial: x0.clone(),
        stages,
    }
}

/// Closed-loop rollout with `reference` applying u_0.
fn ocp_sequence(n_h: usize, ticks: usize, reference: QpSolver, ltv: bool) -> Vec<OcpProblem> {
    let cfg = config(reference);
    let mut x = DVector::zeros(4);
    let mut seq = Vec::with_capacity(ticks);
    for tick in 0..ticks {
        let p = ocp_problem(n_h, &x, tick as f64 * MPC_DT, ltv.then_some(tick));
        let s = ocp::solve_ocp(&p, &cfg);
        let st = &p.stages[0];
        x = &st.a * &x + &st.b * s.x.rows(0, 2);
        seq.push(p);
    }
    seq
}

// ─── Random scenario ────────────────────────────────────────────────────────

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn random_qp(n: usize, rng: &mut Lcg) -> Qp {
    let l = DMatrix::from_fn(n, n, |_, _| rng.next());
    let h = &l * l.transpose() / n as f64 + DMatrix::identity(n, n) * 1e-2;
    let c = DVector::from_fn(n, |_, _| rng.next() * 5.0);
    let me = n / 5;
    let mi = n + n / 10;
    let ae = DMatrix::from_fn(me, n, |_, _| rng.next());
    let x_feas = DVector::from_fn(n, |_, _| rng.next() * 0.1);
    let be = &ae * &x_feas;
    let ai = DMatrix::from_fn(mi, n, |_, _| rng.next());
    let bi = &ai * &x_feas + DVector::from_fn(mi, |_, _| rng.next().abs() * 0.5 + 0.01);
    Qp {
        h,
        c,
        ae: Some(ae),
        be: Some(be),
        ai: Some(ai),
        bi: Some(bi),
    }
}

// ─── Runner ─────────────────────────────────────────────────────────────────

fn available() -> Vec<(&'static str, QpSolver)> {
    // The crate's own textbook Ipm / Admm are slow at these sizes; they are
    // only run when named in SOLVERS.
    let mut v = vec![
        ("activeset", QpSolver::ActiveSet),
        ("ipm", QpSolver::Ipm),
        ("admm", QpSolver::Admm),
        ("daqp_rs", QpSolver::DaqpRs),
        ("daqp_rs_block", QpSolver::DaqpRsBlock),
        ("daqp_rs_fixed", QpSolver::DaqpRs),
        ("daqp_rs_block_fixed", QpSolver::DaqpRsBlock),
        ("daqp_rs_fixed_shift", QpSolver::DaqpRs),
        ("daqp_rs_block_fixed_shift", QpSolver::DaqpRsBlock),
        ("elastiqp_rs", QpSolver::ElastiqpRs),
    ];
    if cfg!(feature = "clarabel") {
        v.push(("clarabel", QpSolver::Clarabel));
    }
    for (name, s, on) in [
        ("qpoases", QpSolver::Qpoases, cfg!(feature = "qpoases")),
        ("daqp", QpSolver::Daqp, cfg!(feature = "daqp")),
        ("proxqp", QpSolver::Proxqp, cfg!(feature = "proxqp")),
        ("osqp", QpSolver::Osqp, cfg!(feature = "osqp")),
        ("hpipm", QpSolver::Hpipm, cfg!(feature = "hpipm")),
        (
            "eiquadprog",
            QpSolver::Eiquadprog,
            cfg!(feature = "eiquadprog"),
        ),
        ("elastiqp", QpSolver::Elastiqp, cfg!(feature = "elastiqp")),
        ("piqp", QpSolver::Piqp, cfg!(feature = "piqp")),
        ("piqp_sparse", QpSolver::PiqpSparse, cfg!(feature = "piqp")),
        (
            "piqp_multistage",
            QpSolver::PiqpMultistage,
            cfg!(feature = "piqp"),
        ),
        ("qpswift", QpSolver::Qpswift, cfg!(feature = "qpswift")),
    ] {
        if on {
            v.push((name, s));
        }
    }
    if let Ok(filter) = std::env::var("SOLVERS") {
        let want: Vec<String> = filter.split(',').map(|s| s.trim().to_lowercase()).collect();
        v.retain(|(n, _)| want.iter().any(|w| w == n));
    } else {
        v.retain(|(n, _)| *n != "ipm" && *n != "admm");
    }
    v
}

fn reference_solver() -> QpSolver {
    if cfg!(feature = "qpoases") {
        QpSolver::Qpoases
    } else if cfg!(feature = "clarabel") {
        QpSolver::Clarabel
    } else {
        QpSolver::ActiveSet
    }
}

struct Row {
    scenario: String,
    dims: (usize, usize, usize),
    solver: &'static str,
    mode: &'static str,
    n: usize,
    ok: usize,
    med_us: f64,
    p99_us: f64,
    max_us: f64,
    med_iter: usize,
    max_dx: f64,
    /// Time of each solve, in order (µs).
    ticks: Vec<f64>,
}

/// Wall-clock budget per scenario × backend × mode (env BENCH_BUDGET_S, default 10 s).
fn budget_s() -> f64 {
    std::env::var("BENCH_BUDGET_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10.0)
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn run(sc: &Scenario, solver: (&'static str, QpSolver), refs: &[DVector<f64>], warm: bool) -> Row {
    let cfg = config(solver.1);
    let mut ws = QpWorkspace::new();
    // The `_fixed` variants promise fixed matrices to the workspace, in the
    // scenarios where that is true (elsewhere they run like the plain ones).
    if solver.0.contains("_fixed")
        && sc
            .seq
            .windows(2)
            .all(|w| w[0].h == w[1].h && w[0].ae == w[1].ae && w[0].ai == w[1].ai)
    {
        ws.set_matrices_fixed(!sc.seq.is_empty());
    }
    // The `_shift` variants also move the working set one stage forward
    // before each solve (QpWorkspace::set_stage_shift), in the MPC scenarios.
    if solver.0.ends_with("_shift") {
        ws.set_stage_shift(sc.stages);
    }
    let (mut times, mut iters) = (Vec::new(), Vec::new());
    let (mut ok, mut max_dx) = (0, 0.0_f64);
    let block_stats = warm && std::env::var("BLOCK_STATS").is_ok();
    let mut agg = [0.0f64; 11];
    let started = Instant::now();
    for (i, xr) in refs.iter().enumerate().take(sc.len()) {
        // A backend far off the pace would hold the whole run: stop it once
        // it has used its time budget and report the solves done so far.
        if started.elapsed().as_secs_f64() > budget_s() {
            break;
        }
        let ws_opt = if warm { Some(&mut ws) } else { None };
        // Only the solve is timed: the independent acceptance check is not.
        let dt;
        let t0 = Instant::now();
        let (s, accepted, x) = if let Some(qp) = sc.seq.get(i) {
            let s = qp.solve(&cfg, ws_opt);
            dt = t0.elapsed();
            let acc = qp.accepted(&s);
            let x = s.x.clone();
            (s, acc, x)
        } else if solver.0 == "daqp_qp" {
            // DAQP (dense) on the stage-ordered QP, for comparison with
            // its multistage solver; conversion included in the time.
            let q = ocp::to_qp(&sc.ocp[i]);
            let qp = Qp {
                h: q.h.clone(),
                c: q.c.clone(),
                ae: Some(q.a_eq.clone()),
                be: Some(q.b_eq.clone()),
                ai: Some(q.a_iq.clone()),
                bi: Some(q.b_iq.clone()),
            };
            let s = qp.solve(&cfg, ws_opt);
            let u = q.controls(&s.x);
            dt = t0.elapsed();
            let acc = ocp_accepted(&sc.ocp[i], s.status, &u, xr);
            (s, acc, u)
        } else {
            let p = &sc.ocp[i];
            let s = match ws_opt {
                Some(w) => ocp::solve_ocp_warm(p, &cfg, w),
                None => ocp::solve_ocp(p, &cfg),
            };
            dt = t0.elapsed();
            if let (true, Some(d)) = (warm && std::env::var("OCP_TRACE").is_ok(), &s.diagnostics) {
                eprintln!(
                    "{} {} tick {i}: {:.1} us iters {} update {:.1} solve {:.1} {}",
                    sc.name,
                    solver.0,
                    dt.as_secs_f64() * 1e6,
                    s.iterations,
                    d.update_ns as f64 * 1e-3,
                    d.solve_ns as f64 * 1e-3,
                    d.raw_status
                );
            }
            let acc = ocp_accepted(p, s.status, &s.x, xr);
            let x = s.x.clone();
            (s, acc, x)
        };
        times.push(dt.as_secs_f64() * 1e6);
        iters.push(s.iterations);
        let st_opt = ws
            .daqp_rs_stats()
            .or_else(|| ws.daqp_ocp().map(|o| o.stats()));
        if let (true, Some(st)) = (block_stats, st_opt) {
            agg[0] += st.iterations as f64;
            agg[1] += st.block_iterations as f64;
            agg[2] += st.block_changes as f64;
            agg[3] += f64::from(u8::from(st.block_fallback));
            agg[4] += (st.scans + st.gram_scans) as f64;
            agg[5] += ws
                .daqp_rs_active()
                .or_else(|| ws.daqp_ocp().map(|o| o.ldp.working_set().len()))
                .unwrap_or(0) as f64;
            agg[9] += st.gram_scans as f64;
            agg[10] += st.gram_misses as f64;
            if let Some(d) = &s.diagnostics {
                agg[6] += d.conversion_ns as f64 * 1e-3;
                agg[7] += (d.update_ns + d.setup_ns) as f64 * 1e-3;
                agg[8] += d.solve_ns as f64 * 1e-3;
            }
        }
        if accepted {
            ok += 1;
            max_dx = max_dx.max((&x - xr).amax());
        }
    }
    if block_stats && !times.is_empty() {
        let k = times.len() as f64;
        eprintln!(
            "  [{} {}] per solve: plain iters {:.1}, block iters {:.1}, block changes {:.1}, fallback {:.0}%, scans {:.1} (cached {:.1}, new columns {:.1}), active {:.1}; mean µs: convert {:.1}, update {:.1}, solve {:.1}",
            sc.name,
            solver.0,
            agg[0] / k,
            agg[1] / k,
            agg[2] / k,
            100.0 * agg[3] / k,
            agg[4] / k,
            agg[9] / k,
            agg[10] / k,
            agg[5] / k,
            agg[6] / k,
            agg[7] / k,
            agg[8] / k
        );
    }
    let ticks = times.clone();
    times.sort_by(f64::total_cmp);
    iters.sort();
    let label = if !sc.ocp.is_empty() && solver.0 == "daqp" && cfg!(feature = "daqp_multistage") {
        "daqp_multistage"
    } else {
        solver.0
    };
    Row {
        scenario: sc.name.clone(),
        dims: sc.dims(),
        solver: label,
        mode: if warm { "warm" } else { "cold" },
        n: times.len(),
        ok,
        med_us: pct(&times, 0.5),
        p99_us: pct(&times, 0.99),
        max_us: *times.last().unwrap(),
        med_iter: iters[iters.len() / 2],
        max_dx,
        ticks,
    }
}

/// Reference for the OCP scenarios: an accurate interior point that
/// solves the uncondensed problem well.
fn ocp_reference() -> QpSolver {
    if cfg!(feature = "piqp") {
        QpSolver::PiqpSparse
    } else if cfg!(feature = "hpipm") {
        QpSolver::Hpipm
    } else if cfg!(feature = "clarabel") {
        QpSolver::Clarabel
    } else {
        QpSolver::ActiveSet
    }
}

fn main() {
    let reference = reference_solver();
    let mut rng = Lcg(42);
    let mut scenarios = vec![
        Scenario::qp(
            "wbc_ref".into(),
            (0..200).map(|k| wbc_tick(k, false)).collect(),
            true,
        ),
        Scenario::qp(
            "wbc_full".into(),
            (0..200).map(|k| wbc_tick(k, true)).collect(),
            true,
        ),
    ];
    // Panda arm WBC: explicit x = [q̈; τ] and τ-eliminated x = q̈.
    for (tag, form) in [
        ("", Formulation::Explicit),
        ("_acc", Formulation::AccelSpace),
    ] {
        for (kind, moving) in [("ref", false), ("full", true)] {
            scenarios.push(Scenario::qp(
                format!("panda{tag}_{kind}"),
                panda_sequence(form, moving, 300),
                true,
            ));
        }
    }
    if let Ok(path) = std::env::var("REAL_QP") {
        for (name, seq) in real_qp_sequences(&path) {
            scenarios.push(Scenario::qp(name, seq, true));
        }
    }
    for nh in [16, 32, 64] {
        let mut sc = Scenario::qp(format!("mpc_N{nh}"), mpc_sequence(nh, 60, reference), true);
        // rows 4·(axis·N + k) + j: two axes of N stages, 4 rows each
        sc.stages = Some(StageShift {
            first_row: 0,
            blocks: 2,
            stages: nh,
            rows_per_stage: 4,
        });
        scenarios.push(sc);
    }
    for n in [10, 40, 160] {
        scenarios.push(Scenario::qp(
            format!("rand_n{n}"),
            (0..30).map(|_| random_qp(n, &mut rng)).collect(),
            false,
        ));
    }
    let ocp_ref = ocp_reference();
    for nh in [16, 32, 64] {
        scenarios.push(Scenario {
            name: format!("ocp_N{nh}"),
            seq: Vec::new(),
            ocp: ocp_sequence(nh, 60, ocp_ref, false),
            warm: true,
            stages: None,
        });
    }
    for nh in [16, 32, 64] {
        scenarios.push(Scenario {
            name: format!("ocp_ltv_N{nh}"),
            seq: Vec::new(),
            ocp: ocp_sequence(nh, 60, ocp_ref, true),
            warm: true,
            stages: None,
        });
    }

    if let Ok(filter) = std::env::var("SCENARIOS") {
        let want: Vec<&str> = filter.split(',').map(str::trim).collect();
        scenarios.retain(|s| want.contains(&s.name.as_str()));
    }
    let solvers = available();
    println!(
        "solver_bench: reference = {reference:?} (OCP: {:?}), accept tol = {ACCEPT_TOL:e} (OCP: rollout violation and relative objective gap {OCP_ACCEPT_TOL:e}), solvers = {:?}\n",
        ocp_reference(),
        solvers.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    println!(
        "| scenario | n/me/mi | solver | mode | ok | median µs | p99 µs | max µs | med iter | max Δx |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut rows = Vec::new();
    let ref_cfg = config(reference);
    let ocp_ref_cfg = config(ocp_ref);
    for sc in &scenarios {
        let is_ocp = !sc.ocp.is_empty();
        let refs: Vec<DVector<f64>> = if is_ocp {
            sc.ocp
                .iter()
                .map(|p| ocp::solve_ocp(p, &ocp_ref_cfg).x)
                .collect()
        } else {
            // Where the reference backend fails a problem, fall back to
            // Clarabel (else ActiveSet) for that tick's reference solution.
            let fb_cfg = config(if cfg!(feature = "clarabel") {
                QpSolver::Clarabel
            } else {
                QpSolver::ActiveSet
            });
            sc.seq
                .iter()
                .map(|q| {
                    let s = q.solve(&ref_cfg, None);
                    if q.accepted(&s) {
                        s.x
                    } else {
                        q.solve(&fb_cfg, None).x
                    }
                })
                .collect()
        };
        // ACTIVE_STATS=1: how many inequalities the reference solution
        // has active (shows how hard the active-set search is).
        if !is_ocp && std::env::var("ACTIVE_STATS").is_ok() {
            let mut act: Vec<usize> = sc
                .seq
                .iter()
                .zip(&refs)
                .map(|(q, x)| match (&q.ai, &q.bi) {
                    (Some(a), Some(b)) => (a * x - b).iter().filter(|r| r.abs() < 1e-6).count(),
                    _ => 0,
                })
                .collect();
            act.sort();
            let nz = act.iter().filter(|&&a| a > 0).count();
            eprintln!(
                "  [{}] active inequalities: median {}, max {}, ticks with any {}/{}",
                sc.name,
                act[act.len() / 2],
                act[act.len() - 1],
                nz,
                act.len()
            );
        }
        // piqp_multistage only differs on stage-ordered (OCP) problems;
        // daqp_qp is dense DAQP on the OCP's QP form.
        let mut list: Vec<(&'static str, QpSolver)> = solvers
            .iter()
            .copied()
            .filter(|(n, _)| is_ocp || *n != "piqp_multistage")
            .collect();
        if is_ocp && list.iter().any(|(n, _)| *n == "daqp") && cfg!(feature = "daqp_multistage") {
            list.push(("daqp_qp", QpSolver::Daqp));
        }
        for &s in &list {
            for warm in [false, true] {
                if warm && !sc.warm {
                    continue;
                }
                // BENCH_REPEAT=k: run k times, keep the run with the
                // smallest median (the quietest, on a shared machine).
                let reps: usize = std::env::var("BENCH_REPEAT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                // BENCH_REPEAT=k: run the sequence k times (each from a
                // fresh workspace, so the same path) and keep the smallest
                // time of every solve, which filters out the noise of a
                // shared machine.
                let mut r = run(sc, s, &refs, warm);
                for _ in 1..reps {
                    let r2 = run(sc, s, &refs, warm);
                    if r2.ticks.len() == r.ticks.len() {
                        for (a, b) in r.ticks.iter_mut().zip(&r2.ticks) {
                            *a = a.min(*b);
                        }
                    }
                }
                if reps > 1 {
                    let mut t = r.ticks.clone();
                    t.sort_by(f64::total_cmp);
                    r.med_us = pct(&t, 0.5);
                    r.p99_us = pct(&t, 0.99);
                    r.max_us = *t.last().unwrap();
                }
                println!(
                    "| {} | {}/{}/{} | {} | {} | {}/{} | {:.1} | {:.1} | {:.1} | {} | {:.1e} |",
                    r.scenario,
                    r.dims.0,
                    r.dims.1,
                    r.dims.2,
                    r.solver,
                    r.mode,
                    r.ok,
                    r.n,
                    r.med_us,
                    r.p99_us,
                    r.max_us,
                    r.med_iter,
                    r.max_dx
                );
                rows.push(r);
            }
        }
    }
    if let Some(path) = std::env::args().nth(1) {
        let mut out = String::from(
            "scenario,n,me,mi,solver,mode,ticks,ok,median_us,p99_us,max_us,median_iter,max_dx\n",
        );
        for r in &rows {
            out += &format!(
                "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{:.3e}\n",
                r.scenario,
                r.dims.0,
                r.dims.1,
                r.dims.2,
                r.solver,
                r.mode,
                r.n,
                r.ok,
                r.med_us,
                r.p99_us,
                r.max_us,
                r.med_iter,
                r.max_dx
            );
        }
        std::fs::write(&path, out).expect("write csv");
        println!("\nwrote {path}");
    }
}
