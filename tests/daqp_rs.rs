//! The Rust port of DAQP (`QpSolver::DaqpRs`) and its block-exchange variant
//! (`QpSolver::DaqpRsBlock`), through the public `solve_qp` API and directly.

use misa_wbc::daqp_rs::{Daqp, Exit, Settings};
use misa_wbc::qp::{
    QpConfig, QpSolution, QpSolver, QpStatus, QpWorkspace, solve_qp, solve_qp_warm,
};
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

type Problem = (
    DMatrix<f64>,
    DVector<f64>,
    DMatrix<f64>,
    DVector<f64>,
    DMatrix<f64>,
    DVector<f64>,
);

fn random_qp(rng: &mut Lcg, n: usize, me: usize, mi: usize) -> Problem {
    let a = DMatrix::from_fn(n, n, |_, _| rng.next());
    let h = &a * a.transpose() + DMatrix::identity(n, n);
    let c = DVector::from_fn(n, |_, _| rng.next());
    let ae = DMatrix::from_fn(me, n, |_, _| rng.next());
    let be = DVector::from_fn(me, |_, _| rng.next() * 0.3);
    let ai = DMatrix::from_fn(mi, n, |_, _| rng.next());
    let bi = DVector::from_fn(mi, |_, _| rng.next().abs() * 0.5 + 0.05);
    (h, c, ae, be, ai, bi)
}

fn cfg(solver: QpSolver) -> QpConfig {
    QpConfig {
        solver,
        max_iters: 10_000,
        feasibility_tol: 1e-8,
        optimality_tol: 1e-8,
        ..Default::default()
    }
}

fn solve(p: &Problem, solver: QpSolver, ws: Option<&mut QpWorkspace>) -> QpSolution {
    let (h, c, ae, be, ai, bi) = p;
    match ws {
        Some(ws) => solve_qp_warm(
            h,
            c,
            Some(ae),
            Some(be),
            Some(ai),
            Some(bi),
            None,
            &cfg(solver),
            ws,
        ),
        None => solve_qp(
            h,
            c,
            Some(ae),
            Some(be),
            Some(ai),
            Some(bi),
            None,
            &cfg(solver),
        ),
    }
}

fn assert_kkt(p: &Problem, sol: &QpSolution, what: &str) {
    let (h, c, ae, be, ai, bi) = p;
    assert_eq!(
        sol.status,
        QpStatus::Optimal,
        "{what}: {:?}",
        sol.diagnostics
    );
    let x = &sol.x;
    let stat = h * x + c + ae.transpose() * &sol.lambda_eq + ai.transpose() * &sol.lambda_iq;
    let scale = 1.0 + c.amax() + sol.lambda_iq.amax() + sol.lambda_eq.amax();
    assert!(
        stat.amax() < 1e-7 * scale,
        "{what}: stationarity {}",
        stat.amax()
    );
    if ae.nrows() > 0 {
        assert!((ae * x - be).amax() < 1e-7, "{what}: equality violated");
    }
    for i in 0..ai.nrows() {
        let slack = bi[i] - (ai.row(i) * x)[0];
        assert!(slack > -1e-7, "{what}: inequality {i} violated by {slack}");
        assert!(sol.lambda_iq[i] > -1e-9, "{what}: negative multiplier {i}");
        assert!(
            sol.lambda_iq[i] * slack.abs() < 1e-6 * scale,
            "{what}: complementarity {i}"
        );
    }
}

const BOTH: [QpSolver; 2] = [QpSolver::DaqpRs, QpSolver::DaqpRsBlock];

#[test]
fn random_problems_satisfy_kkt_and_variants_agree() {
    let mut rng = Lcg(0xDA09);
    for &(n, me, mi) in &[
        (5, 1, 6),
        (12, 0, 30),
        (20, 6, 25),
        (40, 10, 80),
        (60, 20, 60),
        (30, 0, 0),
        (8, 3, 4),
    ] {
        for k in 0..20 {
            let p = random_qp(&mut rng, n, me.min(n), mi);
            let plain = solve(&p, QpSolver::DaqpRs, None);
            let block = solve(&p, QpSolver::DaqpRsBlock, None);
            assert_kkt(&p, &plain, &format!("plain n={n} #{k}"));
            assert_kkt(&p, &block, &format!("block n={n} #{k}"));
            assert!(
                (&plain.x - &block.x).amax() < 1e-7,
                "n={n} #{k}: variants disagree"
            );
        }
    }
}

#[test]
fn hot_start_tracks_a_drifting_sequence() {
    for solver in BOTH {
        for matrices_move in [false, true] {
            let mut rng = Lcg(7);
            let mut p = random_qp(&mut rng, 24, 4, 60);
            let mut ws = QpWorkspace::new();
            let mut warm_iters = 0;
            for tick in 0..60 {
                for v in p.1.iter_mut() {
                    *v += 0.15 * rng.next();
                }
                for v in p.5.iter_mut() {
                    *v = (*v + 0.05 * rng.next()).max(0.02);
                }
                if matrices_move {
                    for v in p.4.iter_mut() {
                        *v += 0.01 * rng.next();
                    }
                    p.0[(tick % 24, tick % 24)] += 0.05;
                }
                let warm = solve(&p, solver, Some(&mut ws));
                let cold = solve(&p, solver, None);
                assert_kkt(&p, &warm, &format!("{solver:?} warm tick {tick}"));
                assert!(
                    (&warm.x - &cold.x).amax() < 1e-7,
                    "{solver:?} tick {tick}: warm != cold"
                );
                if tick > 0 {
                    assert!(warm.diagnostics.as_ref().unwrap().warm_start_used);
                    warm_iters += warm.iterations;
                }
            }
            assert!(warm_iters > 0);
        }
    }
}

#[test]
fn infeasible_and_inconsistent_problems_are_not_optimal() {
    let h = DMatrix::identity(2, 2);
    let c = DVector::zeros(2);
    for solver in BOTH {
        // x0 <= 0 and x0 >= 1
        let ai = DMatrix::from_row_slice(2, 2, &[1., 0., -1., 0.]);
        let bi = DVector::from_vec(vec![0., -1.]);
        let s = solve_qp(&h, &c, None, None, Some(&ai), Some(&bi), None, &cfg(solver));
        assert_eq!(s.status, QpStatus::Infeasible, "{solver:?}");
        // The same equality twice with different right-hand sides
        let ae = DMatrix::from_row_slice(2, 2, &[1., 1., 1., 1.]);
        let be = DVector::from_vec(vec![1., 2.]);
        let s = solve_qp(&h, &c, Some(&ae), Some(&be), None, None, None, &cfg(solver));
        assert_ne!(s.status, QpStatus::Optimal, "{solver:?}");
        // ... and consistently: solvable
        let be = DVector::from_vec(vec![1., 1.]);
        let s = solve_qp(&h, &c, Some(&ae), Some(&be), None, None, None, &cfg(solver));
        assert_eq!(s.status, QpStatus::Optimal, "{solver:?}");
        assert!((s.x[0] - 0.5).abs() < 1e-9 && (s.x[1] - 0.5).abs() < 1e-9);
    }
}

#[test]
fn invalid_input_and_empty_problem() {
    for solver in BOTH {
        let mut ws = QpWorkspace::new();
        let h = DMatrix::identity(2, 2);
        let mut c = DVector::zeros(2);
        let ok = solve_qp_warm(&h, &c, None, None, None, None, None, &cfg(solver), &mut ws);
        assert_eq!(ok.status, QpStatus::Optimal);
        c[0] = f64::NAN;
        let bad = solve_qp_warm(&h, &c, None, None, None, None, None, &cfg(solver), &mut ws);
        assert_eq!(bad.status, QpStatus::NumericalFailure);
        let indefinite = DMatrix::from_row_slice(2, 2, &[1., 2., 2., 1.]);
        let s = solve_qp(
            &indefinite,
            &DVector::zeros(2),
            None,
            None,
            None,
            None,
            None,
            &cfg(solver),
        );
        assert_eq!(s.status, QpStatus::NumericalFailure);
        let h0 = DMatrix::zeros(0, 0);
        let c0 = DVector::zeros(0);
        let ai = DMatrix::zeros(1, 0);
        let s = solve_qp(
            &h0,
            &c0,
            None,
            None,
            Some(&ai),
            Some(&DVector::from_vec(vec![1.])),
            None,
            &cfg(solver),
        );
        assert_eq!(s.status, QpStatus::Optimal);
        let s = solve_qp(
            &h0,
            &c0,
            None,
            None,
            Some(&ai),
            Some(&DVector::from_vec(vec![-1.])),
            None,
            &cfg(solver),
        );
        assert_eq!(s.status, QpStatus::Infeasible);
    }
}

#[test]
fn two_sided_constraints_through_the_slice_api() {
    // min (x0-3)^2 + (x1+3)^2  s.t.  -1 <= x0 <= 1, -1 <= x1 <= 1, x0 + x1 = 0.5 is not imposed
    for patience in [0, 2] {
        let mut s = Daqp::new(Settings {
            block_patience: patience,
            ..Default::default()
        });
        let h = [2., 0., 0., 2.];
        let f = [-6., 6.];
        let a = [1., 0., 0., 1.];
        s.setup(2, 2, &h, &f, &a, &[1., 1.], &[-1., -1.]).unwrap();
        assert_eq!(s.solve(), Exit::Optimal);
        assert!((s.x()[0] - 1.).abs() < 1e-9 && (s.x()[1] + 1.).abs() < 1e-9);
        let mut lam = [0.; 2];
        s.multipliers(&mut lam);
        assert!(
            lam[0] > 0. && lam[1] < 0.,
            "upper positive, lower negative: {lam:?}"
        );
        // Hot start with new vectors: the optimum moves inside the box
        s.update_vectors(&[-1., 0.5], &[1., 1.], &[-1., -1.])
            .unwrap();
        assert_eq!(s.solve(), Exit::Optimal);
        assert!((s.x()[0] - 0.5).abs() < 1e-9 && (s.x()[1] + 0.25).abs() < 1e-9);
        assert!(s.working_set().is_empty());
    }
}
