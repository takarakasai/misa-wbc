//! The structured (Riccati) DAQP-port OCP solver: `ocp::solve_ocp(_warm)`
//! with `QpSolver::DaqpRs` / `DaqpRsBlock`, and `daqp_ocp::DaqpOcp`
//! directly. The reference is Clarabel (interior point) on the
//! stage-ordered QP (`ocp::to_qp`).

use misa_wbc::daqp_ocp::{DaqpOcp, ShiftMode, Stage};
use misa_wbc::daqp_rs::Exit;
use misa_wbc::ocp::{self, OcpProblem, OcpStage};
#[cfg(feature = "clarabel")]
use misa_wbc::qp::QpWorkspace;
use misa_wbc::qp::{QpConfig, QpSolver, QpStatus};
use nalgebra::{DMatrix, DVector};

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

fn cfg(solver: QpSolver) -> QpConfig {
    QpConfig {
        solver,
        feasibility_tol: 1e-9,
        optimality_tol: 1e-9,
        max_iters: 10_000,
        ..Default::default()
    }
}

/// A random time-varying OCP (nx = 3, nu = 2): stable-ish dynamics with a
/// bias, cross terms S, input boxes, a state constraint and a mixed one at
/// some stages (stage 2 has none), one-sided and infinite bounds included.
fn random_ocp(rng: &mut Lcg, n: usize, x0: &[f64]) -> OcpProblem {
    let (nx, nu) = (3, 2);
    let stages = (0..n)
        .map(|k| {
            let a = DMatrix::from_fn(nx, nx, |i, j| {
                (if i == j { 1.0 } else { 0.0 }) + 0.1 * rng.next()
            });
            let b = DMatrix::from_fn(nx, nu, |_, _| 0.3 * rng.next());
            let bias = DVector::from_fn(nx, |_, _| 0.05 * rng.next());
            let l = DMatrix::from_fn(nx, nx, |_, _| rng.next());
            let q_matrix = &l * l.transpose() * 0.5;
            let r_matrix =
                DMatrix::from_diagonal(&DVector::from_fn(nu, |_, _| 0.1 + rng.next().abs()));
            let s_matrix = DMatrix::from_fn(nu, nx, |_, _| 0.05 * rng.next());
            let q = DVector::from_fn(nx, |_, _| rng.next());
            let r = DVector::from_fn(nu, |_, _| 0.2 * rng.next());
            let (c, d, lower, upper) = if k == 2 {
                (
                    DMatrix::zeros(0, nx),
                    DMatrix::zeros(0, nu),
                    DVector::zeros(0),
                    DVector::zeros(0),
                )
            } else {
                let mut c = DMatrix::zeros(4, nx);
                let mut d = DMatrix::zeros(4, nu);
                d[(0, 0)] = 1.0;
                d[(1, 1)] = 1.0;
                c[(2, 0)] = 1.0;
                c[(3, 1)] = 1.0;
                d[(3, 0)] = 0.5;
                let lower = DVector::from_vec(vec![-0.4, f64::NEG_INFINITY, -1.0, -0.8]);
                let upper = DVector::from_vec(vec![0.4, 0.3, f64::INFINITY, 0.8]);
                (c, d, lower, upper)
            };
            OcpStage {
                a,
                b,
                bias,
                q_matrix,
                r_matrix,
                s_matrix,
                q,
                r,
                c,
                d,
                lower,
                upper,
                constant: 0.0,
            }
        })
        .collect();
    OcpProblem {
        initial: DVector::from_column_slice(x0),
        stages,
    }
}

#[cfg(feature = "clarabel")]
#[test]
fn random_time_varying_ocps_match_the_reference() {
    let mut rng = Lcg(7);
    let mut solved = 0;
    for trial in 0..20 {
        let n = 4 + trial % 9;
        let x0 = [0.3 * rng.next(), 0.2 * rng.next(), 0.5 * rng.next()];
        let p = random_ocp(&mut rng, n, &x0);
        let reference = ocp::solve_ocp(&p, &cfg(QpSolver::Clarabel));
        for s in [QpSolver::DaqpRs, QpSolver::DaqpRsBlock] {
            let sol = ocp::solve_ocp(&p, &cfg(s));
            assert_eq!(sol.status, reference.status, "trial {trial} {s:?}");
            if reference.status != QpStatus::Optimal {
                continue;
            }
            assert!(
                (&sol.x - &reference.x).amax() < 1e-5,
                "trial {trial} {s:?}: {} vs {}",
                sol.x,
                reference.x
            );
            assert!(
                (sol.objective - reference.objective).abs()
                    < 1e-6 * (1.0 + reference.objective.abs()),
                "trial {trial} {s:?}"
            );
            assert!(
                (&sol.lambda_iq - &reference.lambda_iq).amax() < 1e-4,
                "trial {trial} {s:?}: {} vs {}",
                sol.lambda_iq,
                reference.lambda_iq
            );
        }
        if reference.status == QpStatus::Optimal {
            solved += 1;
        }
    }
    assert!(solved >= 15, "only {solved} feasible trials");
}

/// A receding horizon on a time-invariant OCP whose references move: every
/// shift mode, warm, agrees with the cold solve on every tick; the matrices
/// change once in the middle (refactorisation with the working set kept).
#[test]
fn warm_receding_horizon_matches_cold_in_every_mode() {
    let mut rng = Lcg(11);
    let base = random_ocp(&mut rng, 24, &[0.0, 0.0, 0.0]);
    let mut tv = base.clone();
    for s in &mut tv.stages {
        s.a = base.stages[0].a.clone();
        s.b = base.stages[0].b.clone();
        s.q_matrix = base.stages[0].q_matrix.clone();
        s.r_matrix = base.stages[0].r_matrix.clone();
        s.s_matrix = base.stages[0].s_matrix.clone();
    }
    let problem_at = |tick: usize| {
        let mut p = tv.clone();
        for (k, s) in p.stages.iter_mut().enumerate() {
            let t = (tick + k) as f64 * 0.3;
            s.q = DVector::from_vec(vec![-t.sin(), 0.5 * t.cos(), 0.2]);
            if tick >= 12 {
                // matrices change from tick 12 on
                s.r_matrix *= 2.0;
            }
        }
        p.initial = DVector::from_vec(vec![0.1 * (tick as f64).sin(), 0.0, -0.05]);
        p
    };
    for mode in ["off", "always", "auto"] {
        for solver in [QpSolver::DaqpRs, QpSolver::DaqpRsBlock] {
            let mut s = DaqpOcp::default();
            s.shift = match mode {
                "off" => ShiftMode::Off,
                "always" => ShiftMode::Always,
                _ => ShiftMode::Auto,
            };
            s.ldp.settings.block_patience = if solver == QpSolver::DaqpRsBlock {
                2
            } else {
                0
            };
            s.ldp.settings.primal_tol = 1e-9;
            for tick in 0..20 {
                let p = problem_at(tick);
                let cold = ocp::solve_ocp(&p, &cfg(solver));
                assert_eq!(cold.status, QpStatus::Optimal);
                let stages = stage_views(&p);
                s.update(p.initial.as_slice(), &stages).unwrap();
                let exit = s.solve();
                assert!(exit.is_solved(), "{mode} {solver:?} tick {tick}: {exit:?}");
                let u = DVector::from_column_slice(s.controls());
                assert!(
                    (&u - &cold.x).amax() < 1e-6,
                    "{mode} {solver:?} tick {tick}"
                );
            }
        }
    }
}

fn stage_views(p: &OcpProblem) -> Vec<Stage<'_>> {
    p.stages
        .iter()
        .map(|s| Stage {
            a: s.a.as_slice(),
            b: s.b.as_slice(),
            bias: s.bias.as_slice(),
            q_mat: s.q_matrix.as_slice(),
            r_mat: s.r_matrix.as_slice(),
            s_mat: s.s_matrix.as_slice(),
            q: s.q.as_slice(),
            r: s.r.as_slice(),
            c: s.c.as_slice(),
            d: s.d.as_slice(),
            lower: s.lower.as_slice(),
            upper: s.upper.as_slice(),
        })
        .collect()
}

#[test]
fn states_follow_the_dynamics() {
    let mut rng = Lcg(3);
    let p = random_ocp(&mut rng, 8, &[0.1, -0.1, 0.2]);
    let mut s = DaqpOcp::default();
    s.update(p.initial.as_slice(), &stage_views(&p)).unwrap();
    assert!(s.solve().is_solved());
    let (nx, nu) = (3, 2);
    let xs = s.states();
    let us = s.controls();
    for (k, st) in p.stages.iter().enumerate() {
        let x = DVector::from_column_slice(&xs[k * nx..(k + 1) * nx]);
        let u = DVector::from_column_slice(&us[k * nu..(k + 1) * nu]);
        let next = &st.a * x + &st.b * u + &st.bias;
        let xn = DVector::from_column_slice(&xs[(k + 1) * nx..(k + 2) * nx]);
        assert!((next - xn).amax() < 1e-12, "stage {k}");
    }
}

#[cfg(feature = "clarabel")]
#[test]
fn infeasible_initial_state_is_reported_and_the_workspace_recovers() {
    let mut rng = Lcg(5);
    // State constraint x[0] >= -1 at stage 0 (C x_0 only): violated by x_0
    let p_bad = random_ocp(&mut rng, 6, &[-2.0, 0.0, 0.0]);
    let mut ws = QpWorkspace::new();
    for solver in [QpSolver::DaqpRs, QpSolver::DaqpRsBlock] {
        let sol = ocp::solve_ocp_warm(&p_bad, &cfg(solver), &mut ws);
        assert_eq!(sol.status, QpStatus::Infeasible, "{solver:?}");
        let mut p_ok = p_bad.clone();
        p_ok.initial = DVector::from_vec(vec![0.0, 0.0, 0.0]);
        let warm = ocp::solve_ocp_warm(&p_ok, &cfg(solver), &mut ws);
        let cold = ocp::solve_ocp(&p_ok, &cfg(QpSolver::Clarabel));
        assert_eq!(warm.status, QpStatus::Optimal);
        assert!((&warm.x - &cold.x).amax() < 1e-5);
    }
}

#[test]
fn singular_input_hessian_is_rejected() {
    let mut rng = Lcg(9);
    let mut p = random_ocp(&mut rng, 5, &[0.0, 0.0, 0.0]);
    for s in &mut p.stages {
        s.r_matrix = DMatrix::zeros(2, 2);
        s.s_matrix = DMatrix::zeros(2, 3);
    }
    // The last stage has no cost-to-go: R + Bᵀ·0·B = 0 is singular.
    let mut s = DaqpOcp::default();
    assert_eq!(
        s.update(p.initial.as_slice(), &stage_views(&p)),
        Err(Exit::NonConvex)
    );
    let sol = ocp::solve_ocp(&p, &cfg(QpSolver::DaqpRs));
    assert_eq!(sol.status, QpStatus::NumericalFailure);
}
