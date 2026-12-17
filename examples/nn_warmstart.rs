//! Warm-starting the Rust DAQP port (`daqp_rs`) from an active set predicted
//! by a small neural network (run with `--release`).
//!
//! ```text
//! cargo run --release --example nn_warmstart                 # all scenarios
//! cargo run --release --example nn_warmstart -- wbc mpc_N32  # a subset
//! NN_HIDDEN=64 NN_EPOCHS=40 NN_TRAIN_EPISODES=80 cargo run --release --example nn_warmstart
//! ```
//!
//! For each scenario a closed-loop (MPC) or open-loop (WBC) simulation with
//! randomised parameters is run, every QP is solved, and the optimal working
//! set is recorded. A multilayer perceptron (ReLU, sigmoid outputs, one per
//! inequality: "active at the optimum") is trained on that data, in this
//! example, with Adam. It is then tested on simulations with other seeds,
//! against the usual ways to start the dual active-set iterations:
//!
//! - `cold`: empty working set (equalities only) every tick;
//! - `warm`: hot start from the previous tick's working set and factors;
//! - `shift` (MPC): the previous tick's working set moved one stage forward
//!   (stage k → k − 1), the classic MPC warm start, applied as a difference;
//! - `nn`: the network's prediction, applied as a difference to the hot-start
//!   set (`Daqp::set_working_set`), every tick, inference time included;
//! - `nn_event`: like `shift` (MPC) or `warm` (WBC), and the prediction
//!   only on ticks with an event the controller can see (contact change;
//!   state off the previous plan, i.e. a push);
//! - `mode_mem` (WBC): hot start, and at a contact change the working set
//!   last seen in the new contact mode (a lookup table, no network);
//! - `oracle`: the true optimal working set (upper bound for any predictor).
//!
//! Every time is the whole tick on the solver side: `update_vectors`, the
//! inference, `set_working_set` and `solve` (the fastest of `NN_REPEATS`
//! runs of the sequence, per tick). First ticks of episodes are left out.
//! `NN_BLOCK=1` turns on block exchanges (as `daqp_rs_block`) for every
//! method. `NN_CSV=path` writes the numbers as CSV; `NN_PUSH_RATE` (1/s, default 1)
//! and `NN_PUSH_STD` (m/s, default 0.05) set the pushes.
//!
//! The matrices are fixed in every scenario (only vectors move), as in the
//! `*_fixed` variants of `solver_bench`: `M Mᵀ` is precomputed once.
//!
//! Scenarios:
//!
//! - `wbc`: the Go2-scale explicit WBC of `solver_bench` (n = 42, 18
//!   equalities, 44 inequalities) at 500 Hz with gaits (stand, trot, pace,
//!   bound): a swing foot's `fz ≥ 0` row becomes `fz = 0`, so its friction
//!   pyramid pins the whole force to zero. References (base acceleration,
//!   nominal forces) drift.
//! - `mpc_N{16,32,64}`: the condensed LIP ZMP MPC of `solver_bench` (n = 2N,
//!   m = 8N, 20 Hz) with random step length / width / period and random
//!   pushes (CoM velocity jumps).

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use std::collections::HashMap;
use std::time::Instant;

use misa_wbc::daqp_rs::{Daqp, Settings};
use misa_wbc::{Dynamics, Formulation, Task, tasks};
use nalgebra::{DMatrix, DVector};

// ─── Utilities ──────────────────────────────────────────────────────────────

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        let mut r = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03);
        r.uniform();
        r
    }
    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// A parametric QP family with fixed `H` and `A` (row-major), and the
/// per-tick data.
struct Family {
    n: usize,
    m: usize,
    h: Vec<f64>,
    a: Vec<f64>,
    /// Rows that are always equalities (never predicted).
    n_eq: usize,
    /// MPC row layout `(blocks, stages, rows per stage)`: row
    /// `b·stages·stride + k·stride + j` belongs to stage `k`. Enables the
    /// `shift` start.
    stages: Option<(usize, usize, usize)>,
}

impl Family {
    /// The previous tick's working set moved one stage forward (the
    /// classic MPC warm start): stage `k` → `k − 1`, stage 0 dropped, the
    /// last stage kept as well.
    fn shift(&self, ws: &[usize], out: &mut Vec<usize>) {
        out.clear();
        let Some((_, nh, stride)) = self.stages else {
            out.extend_from_slice(ws);
            return;
        };
        for &r in ws {
            if r < self.n_eq {
                continue;
            }
            let blk = r / (stride * nh);
            let k = (r % (stride * nh)) / stride;
            let j = r % stride;
            if k > 0 {
                out.push(blk * stride * nh + (k - 1) * stride + j);
            }
            if k + 1 == nh {
                out.push(r);
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

#[derive(Clone)]
struct Tick {
    f: Vec<f64>,
    bu: Vec<f64>,
    bl: Vec<f64>,
    feat: Vec<f32>,
    /// Something the controller can observe changed (contact, push).
    event: bool,
    /// Contact mode (WBC), 0 for MPC.
    mode: u8,
    /// First tick of an episode (left out of the statistics).
    start: bool,
}

/// Optimal working set (mutable rows, upper side) of the latest solve.
fn mutable_ws(s: &Daqp, n_eq: usize, out: &mut Vec<usize>) {
    out.clear();
    out.extend(s.working_set().iter().copied().filter(|&i| i >= n_eq));
    out.sort_unstable();
}

fn new_solver(fam: &Family, t: &Tick) -> Daqp {
    // NN_BLOCK=1: block exchanges (as `daqp_rs_block`) in every method
    let block = env_usize("NN_BLOCK", 0) > 0;
    let mut s = Daqp::new(Settings {
        block_patience: if block { 2 } else { 0 },
        ..Default::default()
    });
    s.setup(fam.n, fam.m, &fam.h, &t.f, &fam.a, &t.bu, &t.bl)
        .expect("setup");
    s.precompute_gram();
    s
}

// ─── WBC scenario ───────────────────────────────────────────────────────────

const NV: usize = 18;
const NA: usize = 12;
const NC: usize = 4;
const NF: usize = 3 * NC;
const MU: f64 = 0.6;
const TAU_MAX: f64 = 23.7;
const TOTAL_MASS: f64 = 15.0;
const WBC_DT: f64 = 0.002;

/// As in `solver_bench` (`s = 0`: matrices do not move).
fn go2_like_system() -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>, DVector<f64>) {
    let s = 0.0_f64;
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

struct WbcModel {
    fam: Family,
    /// Row of each foot's `-fz ≤ 0` (pyramid row 0).
    fz_row: [usize; NC],
    contact_task: Task,
    j_base: DMatrix<f64>,
    d: Dynamics,
    bi: DVector<f64>,
    be: DVector<f64>,
}

impl WbcModel {
    fn new() -> Self {
        let (mass, h_dyn, jc, dj_v) = go2_like_system();
        let d = Dynamics::new(Formulation::Explicit, &mass, &h_dyn, &jc, NA);
        let f = d.forces();
        let mut hard = d.dynamics_task().unwrap()
            + tasks::box_bound(d.tau(), &DVector::from_element(NA, TAU_MAX));
        let n_box = hard.d.nrows();
        for c in 0..NC {
            let mut sel = DMatrix::zeros(3, NF);
            for i in 0..3 {
                sel[(i, 3 * c + i)] = 1.0;
            }
            hard = hard + tasks::friction_pyramid(&(&sel * &f), MU);
        }
        let contact = tasks::zero_contact_acceleration(d.qddot(), &jc, &dj_v);
        let mut j_base = DMatrix::zeros(3, NV);
        for i in 0..3 {
            j_base[(i, i)] = 1.0;
        }
        let n = d.layout().n_decision();
        let (me, mi) = (hard.a.nrows(), hard.d.nrows());
        let m = me + mi;
        // H from the task weights (the references only enter f)
        let track = tasks::cartesian_acceleration(
            d.qddot(),
            &j_base,
            &DVector::zeros(3),
            &DVector::zeros(3),
        ) + tasks::regularize(&f, &DVector::zeros(NF));
        let reg = tasks::track(d.qddot(), &DVector::zeros(NV))
            + tasks::track(d.tau(), &DVector::zeros(NA));
        let mut h = DMatrix::<f64>::identity(n, n) * 1e-6;
        for (t, w) in [(&contact, 1e2), (&track, 1.0), (&reg, 1e-3)] {
            h += w * t.a.transpose() * &t.a;
        }
        let mut a = vec![0.0; m * n];
        for i in 0..me {
            for j in 0..n {
                a[i * n + j] = hard.a[(i, j)];
            }
        }
        for i in 0..mi {
            for j in 0..n {
                a[(me + i) * n + j] = hard.d[(i, j)];
            }
        }
        let mut hr = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                hr[i * n + j] = h[(i, j)];
            }
        }
        let mut fz_row = [0; NC];
        for (c, r) in fz_row.iter_mut().enumerate() {
            *r = me + n_box + 5 * c;
        }
        Self {
            fam: Family {
                n,
                m,
                h: hr,
                a,
                n_eq: me,
                stages: None,
            },
            fz_row,
            contact_task: contact,
            j_base,
            bi: hard.f.clone(),
            be: hard.b.clone(),
            d,
        }
    }

    fn tick(&self, base_ref: [f64; 3], f_nom: [f64; NC], contact: [bool; NC]) -> Tick {
        let f = self.d.forces();
        let mut fn_vec = DVector::zeros(NF);
        for c in 0..NC {
            fn_vec[3 * c + 2] = f_nom[c];
        }
        let track = tasks::cartesian_acceleration(
            self.d.qddot(),
            &self.j_base,
            &DVector::from_row_slice(&base_ref),
            &DVector::zeros(3),
        ) + tasks::regularize(&f, &fn_vec);
        let reg = tasks::track(self.d.qddot(), &DVector::zeros(NV))
            + tasks::track(self.d.tau(), &DVector::zeros(NA));
        let n = self.fam.n;
        let mut c = DVector::zeros(n);
        for (t, w) in [(&self.contact_task, 1e2), (&track, 1.0), (&reg, 1e-3)] {
            c -= w * t.a.transpose() * &t.b;
        }
        let (m, me) = (self.fam.m, self.fam.n_eq);
        let mut bu = vec![0.0; m];
        let mut bl = vec![-1e30; m];
        bu[..me].copy_from_slice(self.be.as_slice());
        bl[..me].copy_from_slice(self.be.as_slice());
        bu[me..].copy_from_slice(self.bi.as_slice());
        let mut mode = 0u8;
        for k in 0..NC {
            if contact[k] {
                mode |= 1 << k;
            } else {
                // swing: -fz = 0 (the pyramid then pins fx, fy to 0)
                bl[self.fz_row[k]] = 0.0;
            }
        }
        let mut feat = Vec::with_capacity(11);
        feat.extend(base_ref.iter().map(|v| *v as f32));
        feat.extend(f_nom.iter().map(|v| *v as f32));
        feat.extend(contact.iter().map(|&b| if b { 1.0 } else { 0.0 }));
        Tick {
            f: c.as_slice().to_vec(),
            bu,
            bl,
            feat,
            event: false,
            mode,
            start: false,
        }
    }
}

/// One WBC episode: random gait, references and duration.
fn wbc_episode(model: &WbcModel, rng: &mut Lcg, ticks: usize) -> Vec<Tick> {
    // gait: 0 stand, 1 trot, 2 pace, 3 bound; phase offsets of the 4 feet
    // (FR, FL, RR, RL)
    let gait = (rng.uniform() * 4.0) as usize;
    let offsets = match gait {
        1 => [0.0, 0.5, 0.5, 0.0],
        2 => [0.0, 0.5, 0.0, 0.5],
        3 => [0.0, 0.0, 0.5, 0.5],
        _ => [0.0; 4],
    };
    let period = rng.range(0.3, 0.6);
    let duty = rng.range(0.5, 0.65);
    let phase0 = rng.uniform();
    let amp = [
        rng.range(0.0, 8.0),
        rng.range(0.0, 8.0),
        rng.range(0.0, 4.0),
    ];
    let freq = [
        rng.range(0.5, 3.0),
        rng.range(0.5, 3.0),
        rng.range(0.5, 3.0),
    ];
    let ph = [
        rng.range(0.0, 6.3),
        rng.range(0.0, 6.3),
        rng.range(0.0, 6.3),
    ];
    let fwob = rng.range(0.0, 0.4);
    let mut prev_mode = 255u8;
    let mut out = Vec::with_capacity(ticks);
    for k in 0..ticks {
        let t = k as f64 * WBC_DT;
        let mut contact = [true; NC];
        if gait != 0 {
            for c in 0..NC {
                let p = (t / period + phase0 + offsets[c]).fract();
                contact[c] = p < duty;
            }
        }
        let n_st = contact.iter().filter(|&&b| b).count().max(1) as f64;
        let mut f_nom = [0.0; NC];
        for c in 0..NC {
            if contact[c] {
                let w = 1.0 + fwob * (2.0 * std::f64::consts::PI * t / period + c as f64).sin();
                f_nom[c] = TOTAL_MASS * 9.81 / n_st * w;
            }
        }
        let mut base_ref = [0.0; 3];
        for i in 0..3 {
            base_ref[i] = amp[i] * (2.0 * std::f64::consts::PI * freq[i] * t + ph[i]).sin();
        }
        let mut tk = model.tick(base_ref, f_nom, contact);
        tk.event = prev_mode != 255 && tk.mode != prev_mode;
        prev_mode = tk.mode;
        out.push(tk);
    }
    out
}

// ─── MPC scenario (condensed LIP ZMP) ───────────────────────────────────────

const MPC_DT: f64 = 0.05;
const ZMP_HALF: f64 = 0.05;
const VEL_MAX: f64 = 0.8;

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

#[derive(Clone, Copy)]
struct Steps {
    len: f64,
    width: f64,
    period: f64,
}

fn zmp_ref(t: f64, s: &Steps) -> [f64; 2] {
    let k = (t / s.period).floor();
    if k < 2.0 {
        return [0.0, 0.0];
    }
    let side = if (k as i64) % 2 == 0 {
        s.width
    } else {
        -s.width
    };
    [s.len * (k - 1.0), side]
}

struct MpcModel {
    fam: Family,
    n_h: usize,
    lip: Lip,
    pu: DMatrix<f64>,
    px: DMatrix<f64>,
    vx: DMatrix<f64>,
    dmat: DMatrix<f64>,
}

impl MpcModel {
    fn new(n_h: usize) -> Self {
        let m = lip(MPC_DT);
        let mut px = DMatrix::zeros(n_h, 2);
        let mut vx = DMatrix::zeros(n_h, 2);
        let mut pu = DMatrix::zeros(n_h, n_h);
        let mut vu = DMatrix::zeros(n_h, n_h);
        let mut ak = [[1.0, 0.0], [0.0, 1.0]];
        let mut ab: Vec<[f64; 2]> = Vec::new();
        let mut cur = m.b;
        for k in 0..n_h {
            let mut r = [[0.0; 2]; 2];
            for i in 0..2 {
                for j in 0..2 {
                    r[i][j] = m.a[i][0] * ak[0][j] + m.a[i][1] * ak[1][j];
                }
            }
            ak = r;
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
        let (q, r, rd) = (1.0, 1e-2, 1e-1);
        let mut dmat = DMatrix::<f64>::identity(n_h, n_h);
        for k in 1..n_h {
            dmat[(k, k - 1)] = -1.0;
        }
        let hax = q * pu.transpose() * &pu
            + r * DMatrix::<f64>::identity(n_h, n_h)
            + rd * dmat.transpose() * &dmat;
        let n = 2 * n_h;
        let mm = 4 * n;
        let mut h = vec![0.0; n * n];
        let mut a = vec![0.0; mm * n];
        for axis in 0..2 {
            let o = axis * n_h;
            for i in 0..n_h {
                for j in 0..n_h {
                    h[(o + i) * n + o + j] = hax[(i, j)];
                }
            }
            for k in 0..n_h {
                let row = 4 * o + 4 * k;
                a[row * n + o + k] = 1.0;
                a[(row + 1) * n + o + k] = -1.0;
                for j in 0..n_h {
                    a[(row + 2) * n + o + j] = vu[(k, j)];
                    a[(row + 3) * n + o + j] = -vu[(k, j)];
                }
            }
        }
        Self {
            fam: Family {
                n,
                m: mm,
                h,
                a,
                n_eq: 0,
                stages: Some((2, n_h, 4)),
            },
            n_h,
            lip: m,
            pu,
            px,
            vx,
            dmat,
        }
    }

    fn tick(&self, x0: &[[f64; 2]; 2], t: f64, steps: &Steps) -> Tick {
        let nh = self.n_h;
        let n = 2 * nh;
        let (q, r, rd) = (1.0, 1e-2, 1e-1);
        let mut f = vec![0.0; n];
        let mut bu = vec![0.0; 4 * n];
        let p0 = zmp_ref(t, steps);
        let mut feat = Vec::with_capacity(4 + 2 * nh);
        for axis in 0..2 {
            feat.push((x0[axis][0] - p0[axis]) as f32);
            feat.push(x0[axis][1] as f32);
        }
        for axis in 0..2 {
            let o = axis * nh;
            let x = DVector::from_vec(x0[axis].to_vec());
            let free_p = &self.px * &x;
            let free_v = &self.vx * &x;
            let pref =
                DVector::from_fn(nh, |k, _| zmp_ref(t + (k + 1) as f64 * MPC_DT, steps)[axis]);
            let mut e0 = DVector::zeros(nh);
            e0[0] = p0[axis];
            let ca = q * self.pu.transpose() * (&free_p - &pref)
                - r * &pref
                - rd * self.dmat.transpose() * &e0;
            f[o..o + nh].copy_from_slice(ca.as_slice());
            for k in 0..nh {
                let row = 4 * o + 4 * k;
                bu[row] = pref[k] + ZMP_HALF;
                bu[row + 1] = -(pref[k] - ZMP_HALF);
                bu[row + 2] = VEL_MAX - free_v[k];
                bu[row + 3] = VEL_MAX + free_v[k];
                feat.push((pref[k] - p0[axis]) as f32);
            }
        }
        Tick {
            f,
            bl: vec![-1e30; 4 * n],
            bu,
            feat,
            event: false,
            mode: 0,
            start: false,
        }
    }
}

/// One closed-loop MPC episode with random steps and pushes; QPs that are
/// infeasible (after a push too strong for the ZMP box) are left out.
fn mpc_episode(model: &MpcModel, rng: &mut Lcg, ticks: usize, push_rate: f64) -> Vec<Tick> {
    let steps = Steps {
        len: rng.range(0.0, 0.15),
        width: rng.range(0.06, 0.12),
        period: rng.range(0.35, 0.6),
    };
    // start from rest, before the first step
    let t_off = rng.range(0.0, steps.period);
    let mut x = [[0.0, 0.0], [0.0, 0.0]];
    let mut failed = 0;
    let mut solver: Option<Daqp> = None;
    let mut out = Vec::with_capacity(ticks);
    let nh = model.n_h;
    for k in 0..ticks {
        let t = t_off + k as f64 * MPC_DT;
        let mut pushed = false;
        if k > 0 && rng.uniform() < push_rate * MPC_DT {
            pushed = true;
            for axis in 0..2 {
                x[axis][1] += rng.normal() * push_std();
            }
        }
        let mut tk = model.tick(&x, t, &steps);
        tk.event = pushed;
        let s = match solver.as_mut() {
            Some(s) => {
                if s.update_vectors(&tk.f, &tk.bu, &tk.bl).is_err() {
                    s.deactivate();
                }
                s
            }
            None => solver.insert(new_solver(&model.fam, &tk)),
        };
        let ex = s.solve();
        let ok = ex.is_solved();
        failed = if ok { 0 } else { failed + 1 };
        if failed >= 3 {
            break; // fell: end the episode
        }
        let mut u = [zmp_ref(t, &steps)[0], zmp_ref(t, &steps)[1]];
        if ok {
            u = [s.x()[0], s.x()[nh]];
            out.push(tk);
        } else {
            s.deactivate();
        }
        for axis in 0..2 {
            let xa = x[axis];
            let m = &model.lip;
            x[axis] = [
                m.a[0][0] * xa[0] + m.a[0][1] * xa[1] + m.b[0] * u[axis],
                m.a[1][0] * xa[0] + m.a[1][1] * xa[1] + m.b[1] * u[axis],
            ];
        }
    }
    out
}

// ─── MLP ────────────────────────────────────────────────────────────────────

struct Mlp {
    /// Layer sizes, input first.
    sizes: Vec<usize>,
    /// Per layer: weights `out x in` row-major, then biases.
    w: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    mean: Vec<f32>,
    inv_std: Vec<f32>,
}

impl Mlp {
    fn new(sizes: &[usize], rng: &mut Lcg) -> Self {
        let mut w = Vec::new();
        let mut b = Vec::new();
        for l in 0..sizes.len() - 1 {
            let (i, o) = (sizes[l], sizes[l + 1]);
            let sc = (2.0 / i as f64).sqrt();
            w.push((0..i * o).map(|_| (rng.normal() * sc) as f32).collect());
            b.push(vec![0.0; o]);
        }
        Self {
            sizes: sizes.to_vec(),
            w,
            b,
            mean: vec![0.0; sizes[0]],
            inv_std: vec![1.0; sizes[0]],
        }
    }

    fn params(&self) -> usize {
        self.w.iter().map(|v| v.len()).sum::<usize>()
            + self.b.iter().map(|v| v.len()).sum::<usize>()
    }

    /// Forward pass; `acts[l]` holds layer `l`'s output (post-ReLU for
    /// hidden layers, logits for the last). `acts[0]` is the normalised
    /// input.
    fn forward(&self, x: &[f32], acts: &mut [Vec<f32>]) {
        for (i, v) in x.iter().enumerate() {
            acts[0][i] = (v - self.mean[i]) * self.inv_std[i];
        }
        let nl = self.w.len();
        for l in 0..nl {
            let (ni, no) = (self.sizes[l], self.sizes[l + 1]);
            let (inp, out) = acts.split_at_mut(l + 1);
            let inp = &inp[l][..ni];
            let out = &mut out[0][..no];
            let w = &self.w[l];
            for o in 0..no {
                let row = &w[o * ni..(o + 1) * ni];
                let mut s = [0.0f32; 8];
                let mut ch = row.chunks_exact(8).zip(inp.chunks_exact(8));
                for (a, b) in &mut ch {
                    for k in 0..8 {
                        s[k] += a[k] * b[k];
                    }
                }
                let rem = ni - ni % 8;
                let mut acc = (s[0] + s[1]) + (s[2] + s[3]) + ((s[4] + s[5]) + (s[6] + s[7]));
                for k in rem..ni {
                    acc += row[k] * inp[k];
                }
                acc += self.b[l][o];
                out[o] = if l + 1 < nl { acc.max(0.0) } else { acc };
            }
        }
    }

    fn buffers(&self) -> Vec<Vec<f32>> {
        self.sizes.iter().map(|&s| vec![0.0; s]).collect()
    }
}

/// Adam on binary cross-entropy; data split over threads per minibatch.
fn train(net: &mut Mlp, xs: &[Vec<f32>], ys: &[Vec<f32>], epochs: usize, rng: &mut Lcg) {
    let d = xs[0].len();
    for i in 0..d {
        let mean = xs.iter().map(|x| x[i] as f64).sum::<f64>() / xs.len() as f64;
        let var = xs.iter().map(|x| (x[i] as f64 - mean).powi(2)).sum::<f64>() / xs.len() as f64;
        net.mean[i] = mean as f32;
        net.inv_std[i] = if var > 1e-12 {
            (1.0 / var.sqrt()) as f32
        } else {
            1.0
        };
    }
    let nl = net.w.len();
    let mut mw: Vec<Vec<f32>> = net.w.iter().map(|v| vec![0.0; v.len()]).collect();
    let mut vw = mw.clone();
    let mut mb: Vec<Vec<f32>> = net.b.iter().map(|v| vec![0.0; v.len()]).collect();
    let mut vb = mb.clone();
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let batch = 128;
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let mut order: Vec<usize> = (0..xs.len()).collect();
    let mut step = 0i32;
    for ep in 0..epochs {
        let lr =
            2e-3 * (0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / epochs as f64).cos())) + 5e-5;
        let lr = lr as f32;
        for i in (1..order.len()).rev() {
            let j = (rng.uniform() * (i + 1) as f64) as usize;
            order.swap(i, j);
        }
        let mut loss_sum = 0.0f64;
        for chunk in order.chunks(batch) {
            let parts: Vec<&[usize]> = chunk.chunks(chunk.len().div_ceil(threads)).collect();
            let net_ref = &*net;
            let results: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>, f64)> = std::thread::scope(|sc| {
                let hs: Vec<_> = parts
                    .iter()
                    .map(|idx| {
                        sc.spawn(move || {
                            let mut gw: Vec<Vec<f32>> =
                                net_ref.w.iter().map(|v| vec![0.0; v.len()]).collect();
                            let mut gb: Vec<Vec<f32>> =
                                net_ref.b.iter().map(|v| vec![0.0; v.len()]).collect();
                            let mut acts = net_ref.buffers();
                            let mut delta = net_ref.buffers();
                            let mut loss = 0.0f64;
                            for &s in idx.iter() {
                                net_ref.forward(&xs[s], &mut acts);
                                let out = &acts[nl];
                                let y = &ys[s];
                                for o in 0..out.len() {
                                    let z = out[o];
                                    let p = 1.0 / (1.0 + (-z).exp());
                                    delta[nl][o] = p - y[o];
                                    loss += (z.max(0.0) - z * y[o] + (1.0 + (-z.abs()).exp()).ln())
                                        as f64;
                                }
                                for l in (0..nl).rev() {
                                    let (ni, no) = (net_ref.sizes[l], net_ref.sizes[l + 1]);
                                    let (dl, dr) = delta.split_at_mut(l + 1);
                                    let dout = &dr[0][..no];
                                    let inp = &acts[l][..ni];
                                    let w = &net_ref.w[l];
                                    let g = &mut gw[l];
                                    for o in 0..no {
                                        let dv = dout[o];
                                        if dv == 0.0 {
                                            continue;
                                        }
                                        gb[l][o] += dv;
                                        let gr = &mut g[o * ni..(o + 1) * ni];
                                        for k in 0..ni {
                                            gr[k] += dv * inp[k];
                                        }
                                    }
                                    if l > 0 {
                                        let din = &mut dl[l][..ni];
                                        din.fill(0.0);
                                        for o in 0..no {
                                            let dv = dout[o];
                                            if dv == 0.0 {
                                                continue;
                                            }
                                            let wr = &w[o * ni..(o + 1) * ni];
                                            for k in 0..ni {
                                                din[k] += dv * wr[k];
                                            }
                                        }
                                        for k in 0..ni {
                                            if inp[k] <= 0.0 {
                                                din[k] = 0.0;
                                            }
                                        }
                                    }
                                }
                            }
                            (gw, gb, loss)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            step += 1;
            let scale = 1.0 / chunk.len() as f32;
            let (c1, c2) = (1.0 - b1.powi(step), 1.0 - b2.powi(step));
            for l in 0..nl {
                for (k, wv) in net.w[l].iter_mut().enumerate() {
                    let g: f32 = results.iter().map(|r| r.0[l][k]).sum::<f32>() * scale;
                    mw[l][k] = b1 * mw[l][k] + (1.0 - b1) * g;
                    vw[l][k] = b2 * vw[l][k] + (1.0 - b2) * g * g;
                    *wv -= lr * (mw[l][k] / c1) / ((vw[l][k] / c2).sqrt() + eps);
                }
                for (k, bv) in net.b[l].iter_mut().enumerate() {
                    let g: f32 = results.iter().map(|r| r.1[l][k]).sum::<f32>() * scale;
                    mb[l][k] = b1 * mb[l][k] + (1.0 - b1) * g;
                    vb[l][k] = b2 * vb[l][k] + (1.0 - b2) * g * g;
                    *bv -= lr * (mb[l][k] / c1) / ((vb[l][k] / c2).sqrt() + eps);
                }
            }
            loss_sum += results.iter().map(|r| r.2).sum::<f64>();
        }
        if ep % 10 == 0 || ep + 1 == epochs {
            eprintln!(
                "    epoch {:3}  loss/sample {:.4}",
                ep,
                loss_sum / xs.len() as f64
            );
        }
    }
}

// ─── Experiment ─────────────────────────────────────────────────────────────

/// Label: optimal working set (mutable rows) as a 0/1 vector over rows
/// `n_eq..m`.
fn label(ws: &[usize], fam: &Family) -> Vec<f32> {
    let mut y = vec![0.0; fam.m - fam.n_eq];
    for &i in ws {
        y[i - fam.n_eq] = 1.0;
    }
    y
}

/// Solve every tick from scratch to get the optimal working sets.
fn reference_sets(fam: &Family, ticks: &[Tick]) -> Vec<Option<Vec<usize>>> {
    let mut s = new_solver(fam, &ticks[0]);
    let mut ws = Vec::new();
    ticks
        .iter()
        .map(|t| {
            s.deactivate();
            if s.update_vectors(&t.f, &t.bu, &t.bl).is_err() {
                return None;
            }
            if !s.solve().is_solved() {
                return None;
            }
            mutable_ws(&s, fam.n_eq, &mut ws);
            Some(ws.clone())
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Cold,
    Warm,
    Shift,
    Nn,
    NnEvent,
    ModeMem,
    Oracle,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Method::Cold => "cold",
            Method::Warm => "warm",
            Method::Shift => "shift",
            Method::Nn => "nn",
            Method::NnEvent => "nn_event",
            Method::ModeMem => "mode_mem",
            Method::Oracle => "oracle",
        }
    }
}

struct TickResult {
    ok: bool,
    iters: usize,
    ns: f64,
    infer_ns: f64,
    dev: f64,
}

fn predict(net: &Mlp, feat: &[f32], acts: &mut [Vec<f32>], fam: &Family, out: &mut Vec<usize>) {
    net.forward(feat, acts);
    out.clear();
    let logits = &acts[acts.len() - 1];
    for (k, &z) in logits.iter().enumerate() {
        if z > 0.0 {
            out.push(fam.n_eq + k);
        }
    }
}

fn run_method(
    fam: &Family,
    ticks: &[Tick],
    refs: &[Option<Vec<usize>>],
    ref_x: &[Option<Vec<f64>>],
    net: &Mlp,
    method: Method,
) -> Vec<TickResult> {
    let mut s = new_solver(fam, &ticks[0]);
    let mut acts = net.buffers();
    let mut pred = Vec::with_capacity(fam.m);
    let mut ws = Vec::new();
    let mut memory: HashMap<u8, Vec<usize>> = HashMap::new();
    let no_lower = vec![false; fam.m];
    let mut out = Vec::with_capacity(ticks.len());
    for (k, t) in ticks.iter().enumerate() {
        let t0 = Instant::now();
        if method == Method::Cold {
            s.deactivate();
        }
        let upd = s.update_vectors(&t.f, &t.bu, &t.bl);
        let mut infer_ns = 0.0;
        if upd.is_ok() {
            match method {
                Method::Nn => {
                    let ti = Instant::now();
                    predict(net, &t.feat, &mut acts, fam, &mut pred);
                    infer_ns = ti.elapsed().as_nanos() as f64;
                    s.set_working_set(&pred, &no_lower);
                }
                Method::NnEvent if t.event => {
                    let ti = Instant::now();
                    predict(net, &t.feat, &mut acts, fam, &mut pred);
                    infer_ns = ti.elapsed().as_nanos() as f64;
                    s.set_working_set(&pred, &no_lower);
                }
                // Between events nn_event starts like shift (MPC) or warm.
                Method::Shift | Method::NnEvent if fam.stages.is_some() => {
                    ws.clear();
                    ws.extend_from_slice(s.working_set());
                    fam.shift(&ws, &mut pred);
                    s.set_working_set(&pred, &no_lower);
                }
                Method::ModeMem if t.event => {
                    if let Some(set) = memory.get(&t.mode) {
                        s.set_working_set(set, &no_lower);
                    }
                }
                Method::Oracle => {
                    if let Some(r) = &refs[k] {
                        s.set_working_set(r, &no_lower);
                    }
                }
                _ => {}
            }
        }
        let exit = match upd {
            Ok(()) => s.solve(),
            Err(e) => e,
        };
        let ns = t0.elapsed().as_nanos() as f64;
        let ok = exit.is_solved();
        let mut dev = f64::NAN;
        if ok {
            if let Some(rx) = &ref_x[k] {
                dev = s
                    .x()
                    .iter()
                    .zip(rx)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
            }
            if method == Method::ModeMem {
                mutable_ws(&s, fam.n_eq, &mut ws);
                memory.insert(t.mode, ws.clone());
            }
        } else {
            s.deactivate();
        }
        out.push(TickResult {
            ok,
            iters: s.stats().iterations,
            ns,
            infer_ns,
            dev,
        });
    }
    out
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

struct Summary {
    n: usize,
    ok: usize,
    it_mean: f64,
    it_p99: f64,
    it_max: f64,
    t_med: f64,
    t_mean: f64,
    t_p99: f64,
    t_max: f64,
    inf_mean: f64,
    dev_max: f64,
}

fn summarize(res: &[TickResult], sel: &[bool]) -> Summary {
    let r: Vec<&TickResult> = res
        .iter()
        .zip(sel)
        .filter(|(_, s)| **s)
        .map(|(r, _)| r)
        .collect();
    let mut it: Vec<f64> = r.iter().map(|r| r.iters as f64).collect();
    let mut t: Vec<f64> = r.iter().map(|r| r.ns / 1e3).collect();
    let nn = r.len().max(1) as f64;
    Summary {
        n: r.len(),
        ok: r.iter().filter(|r| r.ok).count(),
        it_mean: it.iter().sum::<f64>() / nn,
        it_p99: pct(&mut it, 0.99),
        it_max: it.iter().copied().fold(0.0, f64::max),
        t_mean: t.iter().sum::<f64>() / nn,
        t_med: pct(&mut t, 0.5),
        t_p99: pct(&mut t, 0.99),
        t_max: t.iter().copied().fold(0.0, f64::max),
        inf_mean: r.iter().map(|r| r.infer_ns / 1e3).sum::<f64>() / nn,
        dev_max: r
            .iter()
            .filter(|r| r.dev.is_finite())
            .map(|r| r.dev)
            .fold(0.0, f64::max),
    }
}

/// Set differences: (missing, extra) of `pred` against `truth` (sorted).
fn set_diff(pred: &[usize], truth: &[usize]) -> (usize, usize) {
    let miss = truth.iter().filter(|i| !pred.contains(i)).count();
    let extra = pred.iter().filter(|i| !truth.contains(i)).count();
    (miss, extra)
}

fn experiment(
    name: &str,
    fam: &Family,
    train_eps: Vec<Vec<Tick>>,
    test_eps: Vec<Vec<Tick>>,
    csv: &mut String,
) {
    let hidden = env_usize("NN_HIDDEN", 64);
    let layers = env_usize("NN_LAYERS", 2);
    let epochs = env_usize("NN_EPOCHS", 40);
    let repeats = env_usize("NN_REPEATS", 5);
    eprintln!(
        "== {name}: n = {}, m = {} ({} equalities)",
        fam.n, fam.m, fam.n_eq
    );

    // Training data: features -> optimal working set
    let t0 = Instant::now();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for ep in train_eps.iter().filter(|e| !e.is_empty()) {
        let refs = reference_sets(fam, ep);
        for (t, r) in ep.iter().zip(&refs) {
            if let Some(r) = r {
                xs.push(t.feat.clone());
                ys.push(label(r, fam));
            }
        }
    }
    let d_in = xs[0].len();
    let d_out = fam.m - fam.n_eq;
    let mut sizes = vec![d_in];
    sizes.extend(std::iter::repeat_n(hidden, layers));
    sizes.push(d_out);
    let mut rng = Lcg::new(7);
    let mut net = Mlp::new(&sizes, &mut rng);
    eprintln!(
        "  {} samples ({:.1} s to label); MLP {:?}, {} parameters",
        xs.len(),
        t0.elapsed().as_secs_f64(),
        sizes,
        net.params()
    );
    let t1 = Instant::now();
    train(&mut net, &xs, &ys, epochs, &mut rng);
    eprintln!("  trained in {:.1} s", t1.elapsed().as_secs_f64());

    // Test
    let ticks: Vec<Tick> = test_eps
        .into_iter()
        .filter(|e| !e.is_empty())
        .flat_map(|mut e| {
            e[0].start = true;
            e
        })
        .collect();
    let refs = reference_sets(fam, &ticks);
    let ref_x: Vec<Option<Vec<f64>>> = {
        let mut s = new_solver(fam, &ticks[0]);
        ticks
            .iter()
            .map(|t| {
                s.deactivate();
                s.update_vectors(&t.f, &t.bu, &t.bl).ok()?;
                s.solve().is_solved().then(|| s.x().to_vec())
            })
            .collect()
    };
    // Prediction quality: the network, the previous tick's optimal set
    // (what a hot start begins from) and that set shifted by one stage.
    let mut acts = net.buffers();
    let mut pred = Vec::new();
    let mut sh = Vec::new();
    // [nn, prev, shift] x [all, event]: (ticks, exact, missing, extra)
    let mut q = [[[0usize; 4]; 2]; 3];
    let mut act_sum = 0usize;
    let mut prev: Option<&Vec<usize>> = None;
    for (t, r) in ticks.iter().zip(&refs) {
        let Some(r) = r else {
            prev = None;
            continue;
        };
        if t.start {
            prev = None;
        }
        let Some(p) = prev else {
            prev = Some(r);
            continue;
        };
        prev = Some(r);
        act_sum += r.len();
        predict(&net, &t.feat, &mut acts, fam, &mut pred);
        fam.shift(p, &mut sh);
        for (k, cand) in [&pred, p, &sh].into_iter().enumerate() {
            let (a, b) = set_diff(cand, r);
            for sub in [0, 1] {
                if sub == 1 && !t.event {
                    continue;
                }
                let e = &mut q[k][sub];
                e[0] += 1;
                e[1] += usize::from(a + b == 0);
                e[2] += a;
                e[3] += b;
            }
        }
    }
    let ratio = |e: &[usize; 4], i: usize| e[i] as f64 / e[0].max(1) as f64;
    println!("\n### {name}\n");
    println!(
        "n = {}, m = {} ({} equalities), test ticks {} ({} with an event), mean |W*| = {:.1}; MLP {:?} ({} parameters), {} training samples\n",
        fam.n,
        fam.m,
        fam.n_eq,
        ticks.len(),
        ticks.iter().filter(|t| t.event && !t.start).count(),
        act_sum as f64 / q[0][0][0].max(1) as f64,
        sizes,
        net.params(),
        xs.len()
    );
    println!(
        "| start set | exact (all) | exact (events) | missing / extra per tick | missing / extra at events |"
    );
    println!("|---|---|---|---|---|");
    for (k, label) in ["nn", "previous tick", "shifted previous"]
        .iter()
        .enumerate()
    {
        if k == 2 && fam.stages.is_none() {
            continue;
        }
        let (all, ev) = (&q[k][0], &q[k][1]);
        println!(
            "| {label} | {:.1}% | {:.1}% | {:.2} / {:.2} | {:.2} / {:.2} |",
            100.0 * ratio(all, 1),
            100.0 * ratio(ev, 1),
            ratio(all, 2),
            ratio(all, 3),
            ratio(ev, 2),
            ratio(ev, 3)
        );
        csv.push_str(&format!(
            "{name},predict_{},quality,{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},,,\n",
            ["nn", "prev", "shift"][k],
            all[0],
            ev[0],
            ratio(all, 1),
            ratio(ev, 1),
            ratio(all, 2),
            ratio(all, 3),
            ratio(ev, 2),
            ratio(ev, 3)
        ));
    }
    println!();

    let mut methods = vec![Method::Cold, Method::Warm];
    if fam.stages.is_some() {
        methods.push(Method::Shift);
    }
    methods.extend([Method::Nn, Method::NnEvent]);
    if ticks.iter().any(|t| t.mode != 0) {
        methods.push(Method::ModeMem);
    }
    methods.push(Method::Oracle);
    let all: Vec<bool> = ticks.iter().map(|t| !t.start).collect();
    let ev: Vec<bool> = ticks.iter().map(|t| t.event && !t.start).collect();
    let calm: Vec<bool> = ticks.iter().map(|t| !t.event && !t.start).collect();
    println!(
        "| method | ticks | ok | iters mean / p99 / max | µs median / mean / p99 / max | inference µs | event ticks: iters mean / max, µs mean / max | max dev |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for &meth in &methods {
        // Repeat the whole sequence; keep the fastest run of each tick.
        let mut best: Option<Vec<TickResult>> = None;
        for _ in 0..repeats {
            let r = run_method(fam, &ticks, &refs, &ref_x, &net, meth);
            best = Some(match best {
                None => r,
                Some(mut b) => {
                    for (bb, rr) in b.iter_mut().zip(r) {
                        if rr.ns < bb.ns {
                            bb.ns = rr.ns;
                            bb.infer_ns = rr.infer_ns;
                        }
                    }
                    b
                }
            });
        }
        let r = best.unwrap();
        let s = summarize(&r, &all);
        let e = summarize(&r, &ev);
        let q = summarize(&r, &calm);
        println!(
            "| {} | {} | {} | {:.2} / {:.0} / {:.0} | {:.1} / {:.1} / {:.1} / {:.1} | {:.2} | {:.1} / {:.0}, {:.1} / {:.1} | {:.1e} |",
            meth.name(),
            s.n,
            s.ok,
            s.it_mean,
            s.it_p99,
            s.it_max,
            s.t_med,
            s.t_mean,
            s.t_p99,
            s.t_max,
            s.inf_mean,
            e.it_mean,
            e.it_max,
            e.t_mean,
            e.t_max,
            s.dev_max
        );
        for (tag, x) in [("all", &s), ("event", &e), ("calm", &q)] {
            csv.push_str(&format!(
                "{name},{},{tag},{},{},{:.3},{:.1},{:.1},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3e}\n",
                meth.name(),
                x.n,
                x.ok,
                x.it_mean,
                x.it_p99,
                x.it_max,
                x.t_med,
                x.t_mean,
                x.t_p99,
                x.t_max,
                x.inf_mean,
                x.dev_max
            ));
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want = |s: &str| args.is_empty() || args.iter().any(|a| a == s);
    let train_n = env_usize("NN_TRAIN_EPISODES", 60);
    let test_n = env_usize("NN_TEST_EPISODES", 10);
    let push_rate = std::env::var("NN_PUSH_RATE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    let mut csv = String::from(
        "scenario,method,subset,ticks,ok,iters_mean,iters_p99,iters_max,us_median,us_mean,us_p99,us_max,infer_us_mean,max_dev\n",
    );
    if want("wbc") {
        let model = WbcModel::new();
        let mut rng = Lcg::new(1);
        let train_eps = (0..train_n)
            .map(|_| wbc_episode(&model, &mut rng, 750))
            .collect();
        let mut rng = Lcg::new(1001);
        let test_eps = (0..test_n)
            .map(|_| wbc_episode(&model, &mut rng, 1500))
            .collect();
        experiment("wbc", &model.fam, train_eps, test_eps, &mut csv);
    }
    for n_h in [16, 32, 64] {
        let name = format!("mpc_N{n_h}");
        if !want(&name) {
            continue;
        }
        let model = MpcModel::new(n_h);
        let mut rng = Lcg::new(2 + n_h as u64);
        let train_eps = (0..train_n * 2)
            .map(|_| mpc_episode(&model, &mut rng, 200, push_rate))
            .collect();
        let mut rng = Lcg::new(2002 + n_h as u64);
        let test_eps: Vec<Vec<Tick>> = (0..test_n)
            .map(|_| mpc_episode(&model, &mut rng, 400, push_rate))
            .collect();
        let fell = test_eps.iter().filter(|e| e.len() < 395).count();
        eprintln!("  {fell} of {test_n} test episodes ended early (pushed over)");
        experiment(&name, &model.fam, train_eps, test_eps, &mut csv);
    }
    if let Ok(path) = std::env::var("NN_CSV") {
        std::fs::write(&path, csv).expect("write csv");
        eprintln!("wrote {path}");
    }
}

/// Standard deviation of a push (CoM velocity jump per axis, m/s).
fn push_std() -> f64 {
    std::env::var("NN_PUSH_STD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.05)
}
