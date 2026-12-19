//! The Rust port of ElastiQP (`QpSolver::ElastiqpRs`) through the public
//! `solve_qp` API: the hard QP's solution when it is feasible (same as the
//! DAQP port), `Infeasible` with the least-violating point otherwise, and
//! hot starts that agree with cold solves.

use misa_wbc::qp::{QpConfig, QpSolver, QpStatus, QpWorkspace, solve_qp, solve_qp_warm};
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
        ..Default::default()
    }
}

type Qp = (
    DMatrix<f64>,
    DVector<f64>,
    DMatrix<f64>,
    DVector<f64>,
    DMatrix<f64>,
    DVector<f64>,
);

fn random(rng: &mut Lcg, n: usize, me: usize, mi: usize) -> Qp {
    let g = DMatrix::from_fn(n, n, |_, _| rng.next());
    let h = &g * g.transpose() + DMatrix::identity(n, n) * 0.1;
    let c = DVector::from_fn(n, |_, _| rng.next());
    let ae = DMatrix::from_fn(me, n, |_, _| rng.next());
    let x0 = DVector::from_fn(n, |_, _| 0.1 * rng.next());
    let be = &ae * &x0;
    let ai = DMatrix::from_fn(mi, n, |_, _| rng.next());
    let bi = &ai * &x0 + DVector::from_fn(mi, |_, _| 0.05 + 0.3 * rng.next().abs());
    (h, c, ae, be, ai, bi)
}

#[test]
fn feasible_qps_match_daqp_rs_and_hot_start() {
    let mut rng = Lcg(0xe1a5_0001);
    let mut ws = QpWorkspace::default();
    let (h, mut c, ae, be, ai, mut bi) = random(&mut rng, 12, 3, 30);
    for step in 0..30 {
        for v in c.iter_mut().chain(bi.iter_mut()) {
            *v += 0.02 * rng.next();
        }
        let el = solve_qp(
            &h,
            &c,
            Some(&ae),
            Some(&be),
            Some(&ai),
            Some(&bi),
            None,
            &cfg(QpSolver::ElastiqpRs),
        );
        let dq = solve_qp(
            &h,
            &c,
            Some(&ae),
            Some(&be),
            Some(&ai),
            Some(&bi),
            None,
            &cfg(QpSolver::DaqpRs),
        );
        let warm = solve_qp_warm(
            &h,
            &c,
            Some(&ae),
            Some(&be),
            Some(&ai),
            Some(&bi),
            None,
            &cfg(QpSolver::ElastiqpRs),
            &mut ws,
        );
        assert_eq!(el.status, QpStatus::Optimal, "step {step}");
        assert_eq!(dq.status, QpStatus::Optimal, "step {step}");
        assert_eq!(warm.status, QpStatus::Optimal, "step {step}");
        assert!((&el.x - &dq.x).amax() < 1e-6, "step {step}");
        assert!((&el.lambda_iq - &dq.lambda_iq).amax() < 1e-5, "step {step}");
        assert!((&warm.x - &el.x).amax() < 1e-8, "step {step}");
        assert_eq!(warm.diagnostics.unwrap().warm_start_used, step > 0);
    }
}

#[test]
fn infeasible_inequalities_give_the_least_violating_point() {
    // min ½‖x‖²  s.t.  x0 ≥ 1, x0 ≤ −1 (conflicting), x1 ≤ −0.5.
    let h = DMatrix::identity(2, 2);
    let c = DVector::zeros(2);
    let ai = DMatrix::from_row_slice(3, 2, &[-1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let bi = DVector::from_vec(vec![-1.0, -1.0, -0.5]);
    let sol = solve_qp(
        &h,
        &c,
        None,
        None,
        Some(&ai),
        Some(&bi),
        None,
        &cfg(QpSolver::ElastiqpRs),
    );
    assert_eq!(sol.status, QpStatus::Infeasible);
    // The ℓ1 penalty splits the conflict symmetrically; the satisfiable row
    // holds exactly.
    assert!(sol.x[0].abs() < 1e-9, "{}", sol.x);
    assert!((sol.x[1] + 0.5).abs() < 1e-9, "{}", sol.x);
}
