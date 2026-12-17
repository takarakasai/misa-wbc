//! Tuning harness for the Riccati DAQP-port OCP solver (`ocp::solve_ocp_warm`
//! with `QpSolver::DaqpRs` / `DaqpRsBlock`), on the uncondensed LIP-ZMP MPC
//! of `solver_bench` (`ocp_N{n}`), without the native backends.
//!
//! ```text
//! cargo run --release --example ocp_riccati_tune -- 64 block 5
//! ```
//!
//! Arguments: horizon (64), `plain` or `block` (block), passes (5). Each
//! pass solves the 60-tick closed-loop sequence warm from a fresh
//! workspace; the smallest time of every tick over the passes is reported
//! (median, mean, max), with the iteration counts of the last pass. Under
//! `valgrind --tool=callgrind` (passes 1) the instruction count is a
//! noise-free measure of the work.

use std::time::Instant;

use misa_wbc::ocp::{self, OcpProblem, OcpStage};
use misa_wbc::qp::{QpConfig, QpSolver, QpWorkspace};
use nalgebra::{DMatrix, DVector};

const MPC_DT: f64 = 0.05;
const ZMP_HALF: f64 = 0.05;
const VEL_MAX: f64 = 0.8;

fn lip(dt: f64) -> ([[f64; 2]; 2], [f64; 2]) {
    let w = (9.81_f64 / 0.8).sqrt();
    let (ch, sh) = ((w * dt).cosh(), (w * dt).sinh());
    ([[ch, sh / w], [w * sh, ch]], [1.0 - ch, -w * sh])
}

fn zmp_ref(t: f64) -> [f64; 2] {
    let step = 0.4;
    let k = (t / step).floor();
    if k < 2.0 {
        return [0.0, 0.0];
    }
    let side = if (k as i64) % 2 == 0 { 0.1 } else { -0.1 };
    [0.1 * (k - 1.0), side]
}

/// As `ocp_problem` in `solver_bench`.
fn ocp_problem(n_h: usize, x0: &DVector<f64>, t: f64) -> OcpProblem {
    let (la, lb) = lip(MPC_DT);
    let (q, r) = (1.0, 1e-2);
    let mut a = DMatrix::zeros(4, 4);
    let mut b = DMatrix::zeros(4, 2);
    for axis in 0..2 {
        let o = 2 * axis;
        for i in 0..2 {
            for j in 0..2 {
                a[(o + i, o + j)] = la[i][j];
            }
            b[(o + i, axis)] = lb[i];
        }
    }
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
            OcpStage {
                a: a.clone(),
                b: b.clone(),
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_h: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(64);
    let solver = match args.get(2).map(String::as_str) {
        Some("plain") => QpSolver::DaqpRs,
        _ => QpSolver::DaqpRsBlock,
    };
    let passes: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5);
    let cfg = QpConfig {
        solver,
        max_iters: 10_000,
        feasibility_tol: 1e-7,
        optimality_tol: 1e-7,
        ..Default::default()
    };
    // Closed-loop sequence (applying u_0 of this solver)
    let mut x = DVector::zeros(4);
    let mut seq = Vec::new();
    for tick in 0..60 {
        let p = ocp_problem(n_h, &x, tick as f64 * MPC_DT);
        let s = ocp::solve_ocp(&p, &cfg);
        let st = &p.stages[0];
        x = &st.a * &x + &st.b * s.x.rows(0, 2);
        seq.push(p);
    }
    let mut best = vec![f64::INFINITY; seq.len()];
    let mut iters = vec![0; seq.len()];
    for _ in 0..passes {
        let mut ws = QpWorkspace::new();
        for (i, p) in seq.iter().enumerate() {
            let t0 = Instant::now();
            let s = ocp::solve_ocp_warm(p, &cfg, &mut ws);
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            assert!(
                s.status == misa_wbc::qp::QpStatus::Optimal,
                "tick {i}: {:?}",
                s.status
            );
            best[i] = best[i].min(dt);
            iters[i] = s.iterations;
        }
    }
    let mut sorted = best.clone();
    sorted.sort_by(f64::total_cmp);
    let mean = best.iter().sum::<f64>() / best.len() as f64;
    // Ticks after the first two (which build M and M Mᵀ)
    let steady: Vec<f64> = best[2..].to_vec();
    let mut ss = steady.clone();
    ss.sort_by(f64::total_cmp);
    println!(
        "N={n_h} {solver:?}: median {:.1} µs, mean {:.1}, steady mean {:.1}, p90 {:.1}, max {:.1}; iterations {:?}",
        sorted[sorted.len() / 2],
        mean,
        steady.iter().sum::<f64>() / steady.len() as f64,
        ss[ss.len() * 9 / 10],
        sorted[sorted.len() - 1],
        iters
    );
}
