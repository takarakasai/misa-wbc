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

/// One problem with fixed matrices and drifting vectors, through the slice
/// API: constraints `|x_i| <= 1` and random two-sided rows.
fn fixed_matrix_sequence(n: usize, m: usize, ticks: usize) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let mut rng = Lcg(77);
    let g = DMatrix::from_fn(n, n, |_, _| rng.next());
    let h = &g * g.transpose() + DMatrix::identity(n, n);
    let mut a = vec![0.0; m * n];
    for i in 0..m {
        if i < n {
            a[i * n + i] = 1.0;
        } else {
            for j in 0..n {
                a[i * n + j] = rng.next();
            }
        }
    }
    let mut f = vec![0.0; n];
    let fs = (0..ticks)
        .map(|_| {
            for v in f.iter_mut() {
                *v = 0.8 * *v + 6.0 * rng.next();
            }
            f.clone()
        })
        .collect();
    (h.transpose().as_slice().to_vec(), a, fs)
}

#[test]
fn gram_cache_gives_the_same_iterates() {
    let (n, m) = (12, 40);
    let (h, a, fs) = fixed_matrix_sequence(n, m, 60);
    let (bu, bl) = (vec![1.0; m], vec![-1.0; m]);
    for block in [0, 2] {
        let mut solvers = [true, false].map(|gram_cache| {
            let mut s = Daqp::new(Settings {
                gram_cache,
                block_patience: block,
                ..Default::default()
            });
            s.setup(n, m, &h, &fs[0], &a, &bu, &bl).unwrap();
            s
        });
        let (mut used, mut active) = (0, 0);
        for (t, f) in fs.iter().enumerate() {
            let mut xs = Vec::new();
            for s in solvers.iter_mut() {
                s.update_vectors(f, &bu, &bl).unwrap();
                assert_eq!(s.solve(), Exit::Optimal, "block {block} tick {t}");
                xs.push(s.x().to_vec());
            }
            for (p, q) in xs[0].iter().zip(&xs[1]) {
                assert!((p - q).abs() < 1e-9, "block {block} tick {t}: {p} vs {q}");
            }
            let (with, without) = (solvers[0].stats(), solvers[1].stats());
            assert_eq!(
                with.iterations, without.iterations,
                "block {block} tick {t}"
            );
            assert_eq!(without.gram_scans + without.gram_misses, 0);
            used += with.gram_scans + with.gram_misses;
            active += solvers[0].working_set().len();
            if block > 0 && t > 0 {
                assert_eq!(with.scans, usize::from(with.block_fallback) * with.scans);
            }
        }
        assert!(active > 0, "the sequence should activate constraints");
        assert!(used > 0, "the cache should have been used");
        // New matrices drop the cache: the next solve does not use it.
        let s = &mut solvers[0];
        let mut a2 = a.clone();
        a2[(m - 1) * n] += 0.5;
        s.update_matrices(&h, &a2).unwrap();
        s.update_vectors(&fs[1], &bu, &bl).unwrap();
        assert_eq!(s.solve(), Exit::Optimal);
        assert_eq!(s.stats().gram_scans + s.stats().gram_misses, 0);
        let mut fresh = Daqp::new(Settings {
            block_patience: block,
            ..Default::default()
        });
        fresh.setup(n, m, &h, &fs[1], &a2, &bu, &bl).unwrap();
        assert_eq!(fresh.solve(), Exit::Optimal);
        for (p, q) in s.x().iter().zip(fresh.x()) {
            assert!((p - q).abs() < 1e-8);
        }
    }
}

#[test]
fn fixed_matrices_promise_skips_the_comparison_only() {
    let mut rng = Lcg(5);
    let base = random_qp(&mut rng, 10, 2, 30);
    for solver in [QpSolver::DaqpRs, QpSolver::DaqpRsBlock] {
        let (mut plain, mut fixed) = (QpWorkspace::new(), QpWorkspace::new());
        fixed.set_matrices_fixed(true);
        let mut p = base.clone();
        for t in 0..30 {
            for v in p.1.iter_mut() {
                *v += 0.4 * rng.next();
            }
            let a = solve(&p, solver, Some(&mut plain));
            let b = solve(&p, solver, Some(&mut fixed));
            assert_eq!(a.status, QpStatus::Optimal, "{solver:?} tick {t}");
            assert_eq!(b.status, QpStatus::Optimal, "{solver:?} tick {t}");
            assert_kkt(&p, &b, "fixed");
            assert!((&a.x - &b.x).amax() < 1e-9, "{solver:?} tick {t}");
        }
        // Withdrawing the promise makes a changed matrix count again.
        fixed.set_matrices_fixed(false);
        p.4[(0, 0)] += 0.3;
        let b = solve(&p, solver, Some(&mut fixed));
        assert_eq!(b.status, QpStatus::Optimal);
        assert_kkt(&p, &b, "after the promise");
    }
}

/// KKT residuals of `sol`: (stationarity, primal violation, complementarity).
fn kkt_residuals(p: &Problem, sol: &QpSolution) -> (f64, f64, f64) {
    let (h, c, ae, be, ai, bi) = p;
    let x = &sol.x;
    let stat = h * x + c + ae.transpose() * &sol.lambda_eq + ai.transpose() * &sol.lambda_iq;
    let mut viol = if ae.nrows() > 0 {
        (ae * x - be).amax()
    } else {
        0.0
    };
    let mut comp = 0.0f64;
    for i in 0..ai.nrows() {
        let slack = bi[i] - (ai.row(i) * x)[0];
        viol = viol.max(-slack).max(-sol.lambda_iq[i]);
        comp = comp.max(sol.lambda_iq[i] * slack.abs());
    }
    (stat.amax(), viol, comp)
}

/// A random problem with a Hessian of rank `rank < n`, bounded by a box.
fn singular_qp(rng: &mut Lcg, n: usize, rank: usize, me: usize, mi: usize) -> Problem {
    let g = DMatrix::from_fn(n, rank, |_, _| rng.next());
    let h = &g * g.transpose();
    let c = DVector::from_fn(n, |_, _| rng.next());
    let ae = DMatrix::from_fn(me, n, |_, _| rng.next());
    let be = DVector::from_fn(me, |_, _| rng.next() * 0.1);
    let mut ai = DMatrix::zeros(2 * n + mi, n);
    let mut bi = DVector::zeros(2 * n + mi);
    for i in 0..n {
        ai[(i, i)] = 1.0;
        ai[(n + i, i)] = -1.0;
        bi[i] = 2.0;
        bi[n + i] = 2.0;
    }
    for i in 0..mi {
        for j in 0..n {
            ai[(2 * n + i, j)] = rng.next();
        }
        bi[2 * n + i] = rng.next().abs() * 0.5 + 0.3;
    }
    (h, c, ae, be, ai, bi)
}

#[test]
fn singular_hessians_are_solved_by_proximal_iterations() {
    let mut rng = Lcg(0x5106);
    // rank 0 is a linear program
    for &(n, rank, me, mi) in &[
        (4, 0, 0, 3),
        (6, 2, 1, 4),
        (12, 5, 2, 10),
        (25, 10, 5, 20),
        (40, 39, 8, 30),
    ] {
        for _ in 0..5 {
            let p = singular_qp(&mut rng, n, rank, me, mi);
            let mut objs = Vec::new();
            for solver in BOTH {
                let sol = solve(&p, solver, None);
                let what = format!("{solver:?} n={n} rank={rank}");
                assert_eq!(
                    sol.status,
                    QpStatus::Optimal,
                    "{what}: {:?}",
                    sol.diagnostics
                );
                let (stat, viol, comp) = kkt_residuals(&p, &sol);
                let scale = 1.0 + p.1.amax() + sol.lambda_iq.amax() + sol.lambda_eq.amax();
                assert!(stat < 1e-5 * scale, "{what}: stationarity {stat}");
                assert!(viol < 1e-7, "{what}: violation {viol}");
                assert!(comp < 1e-5 * scale, "{what}: complementarity {comp}");
                objs.push((0.5 * sol.x.transpose() * &p.0 * &sol.x)[0] + p.1.dot(&sol.x));
            }
            // The minimiser need not be unique; the optimal value is.
            assert!(
                (objs[0] - objs[1]).abs() < 1e-5 * (1.0 + objs[0].abs()),
                "n={n} rank={rank}: {objs:?}"
            );
        }
    }
}

#[test]
fn singular_hessian_hot_start_and_unbounded() {
    let mut rng = Lcg(0xBEEF);
    for solver in BOTH {
        let mut p = singular_qp(&mut rng, 15, 6, 3, 12);
        let mut ws = QpWorkspace::new();
        for t in 0..40 {
            for v in p.1.iter_mut() {
                *v += 0.2 * rng.next();
            }
            let sol = solve(&p, solver, Some(&mut ws));
            assert_eq!(sol.status, QpStatus::Optimal, "{solver:?} tick {t}");
            let (stat, viol, comp) = kkt_residuals(&p, &sol);
            let scale = 1.0 + p.1.amax() + sol.lambda_iq.amax() + sol.lambda_eq.amax();
            assert!(
                stat < 1e-5 * scale && viol < 1e-7 && comp < 1e-5 * scale,
                "{solver:?} tick {t}: {stat} {viol} {comp}"
            );
        }
    }
    // min x0 over x1 <= 1: unbounded below along -x0
    let (n, m) = (2, 1);
    for block_patience in [0, 2] {
        let mut s = Daqp::new(Settings {
            block_patience,
            ..Default::default()
        });
        s.setup(
            n,
            m,
            &[0.0, 0.0, 0.0, 1.0],
            &[1.0, 0.0],
            &[0.0, 1.0],
            &[1.0],
            &[-1e30],
        )
        .unwrap();
        assert!(s.prox_eps() > 0.0);
        assert_eq!(s.solve(), Exit::Unbounded);
        // Bounded once x0 >= -3 is added
        let mut s = Daqp::new(Settings {
            block_patience,
            ..Default::default()
        });
        s.setup(
            2,
            2,
            &[0.0, 0.0, 0.0, 1.0],
            &[1.0, 0.0],
            &[0.0, 1.0, 1.0, 0.0],
            &[1.0, 1e30],
            &[-1e30, -3.0],
        )
        .unwrap();
        assert_eq!(s.solve(), Exit::Optimal);
        assert!(
            (s.x()[0] + 3.0).abs() < 1e-7 && s.x()[1].abs() < 1e-6,
            "{:?}",
            s.x()
        );
        assert!(s.stats().prox_iterations > 0);
    }
    // An indefinite Hessian is still refused
    let mut s = Daqp::new(Settings::default());
    assert_eq!(
        s.setup(
            2,
            1,
            &[1.0, 0.0, 0.0, -1.0],
            &[0.0, 0.0],
            &[1.0, 0.0],
            &[1.0],
            &[-1.0]
        ),
        Err(Exit::NonConvex)
    );
}

#[test]
fn set_working_set_starts_from_a_given_set() {
    let (n, m) = (12, 40);
    let (h, a, fs) = fixed_matrix_sequence(n, m, 40);
    let (bu, bl) = (vec![1.0; m], vec![-1.0; m]);
    let mut rng = Lcg(5);
    for gram_cache in [true, false] {
        let settings = Settings {
            gram_cache,
            ..Default::default()
        };
        let mut reference = Daqp::new(settings.clone());
        let mut exact = Daqp::new(settings.clone());
        let mut noisy = Daqp::new(settings.clone());
        for s in [&mut reference, &mut exact, &mut noisy] {
            s.setup(n, m, &h, &fs[0], &a, &bu, &bl).unwrap();
        }
        let mut solved_at_once = 0;
        for (t, f) in fs.iter().enumerate() {
            reference.deactivate();
            reference.update_vectors(f, &bu, &bl).unwrap();
            assert_eq!(reference.solve(), Exit::Optimal);
            let x_ref = reference.x().to_vec();
            let ids = reference.working_set().to_vec();
            // Side of each active constraint from the primal solution.
            let lower: Vec<bool> = ids
                .iter()
                .map(|&i| {
                    let ax: f64 = (0..n).map(|j| a[i * n + j] * x_ref[j]).sum();
                    (ax - bl[i]).abs() < (ax - bu[i]).abs()
                })
                .collect();

            // The optimal set: nothing left to do but confirm it.
            exact.update_vectors(f, &bu, &bl).unwrap();
            exact.set_working_set(&ids, &lower);
            assert_eq!(exact.solve(), Exit::Optimal, "tick {t}");
            solved_at_once += usize::from(exact.stats().iterations <= 1);
            // A wrong set (random members, random sides): still the optimum.
            let wrong: Vec<usize> = (0..m).filter(|_| rng.next() > 0.6).take(n).collect();
            let wrong_lower: Vec<bool> = wrong.iter().map(|_| rng.next() > 0.0).collect();
            noisy.update_vectors(f, &bu, &bl).unwrap();
            noisy.set_working_set(&wrong, &wrong_lower);
            assert_eq!(noisy.solve(), Exit::Optimal, "tick {t}");
            for s in [&exact, &noisy] {
                for (p, q) in s.x().iter().zip(&x_ref) {
                    assert!(
                        (p - q).abs() < 1e-8,
                        "gram {gram_cache} tick {t}: {p} vs {q}"
                    );
                }
            }
        }
        assert_eq!(solved_at_once, fs.len(), "gram {gram_cache}");
    }
}

/// Integrator MPC `p_{k+1} = p_k + u_k` tracking a sine with `|u| ≤ 0.3`
/// and `|p| ≤ 0.8`, condensed: rows per stage `[u_k ≤, −u_k ≤, p_k ≤, −p_k ≤]`.
fn integrator_mpc(nh: usize, p0: f64, t: usize) -> Problem {
    let pm = DMatrix::from_fn(nh, nh, |i, j| if j <= i { 1.0 } else { 0.0 });
    let h = pm.transpose() * &pm + DMatrix::identity(nh, nh) * 1e-2;
    let pref = DVector::from_fn(nh, |k, _| 1.2 * (0.15 * (t + k + 1) as f64).sin());
    let free = DVector::from_element(nh, p0);
    let c = pm.transpose() * (&free - &pref);
    let mut ai = DMatrix::zeros(4 * nh, nh);
    let mut bi = DVector::zeros(4 * nh);
    for k in 0..nh {
        ai[(4 * k, k)] = 1.0;
        ai[(4 * k + 1, k)] = -1.0;
        bi[4 * k] = 0.3;
        bi[4 * k + 1] = 0.3;
        for j in 0..=k {
            ai[(4 * k + 2, j)] = 1.0;
            ai[(4 * k + 3, j)] = -1.0;
        }
        bi[4 * k + 2] = 0.8 - p0;
        bi[4 * k + 3] = 0.8 + p0;
    }
    (h, c, DMatrix::zeros(0, nh), DVector::zeros(0), ai, bi)
}

#[test]
fn stage_shift_keeps_solutions_and_saves_iterations() {
    use misa_wbc::qp::StageShift;
    let nh = 20;
    for solver in [QpSolver::DaqpRs, QpSolver::DaqpRsBlock] {
        let mut plain = QpWorkspace::new();
        let mut shifted = QpWorkspace::new();
        shifted.set_stage_shift(Some(StageShift {
            first_row: 0,
            blocks: 1,
            stages: nh,
            rows_per_stage: 4,
        }));
        for ws in [&mut plain, &mut shifted] {
            ws.set_matrices_fixed(true);
        }
        let (mut it_plain, mut it_shift) = (0, 0);
        let mut p0 = 0.0;
        for t in 0..80 {
            let p = integrator_mpc(nh, p0, t);
            let a = solve(&p, solver, Some(&mut plain));
            let b = solve(&p, solver, Some(&mut shifted));
            let cold = solve(&p, solver, None);
            assert_eq!(a.status, QpStatus::Optimal, "{solver:?} t {t}");
            assert_eq!(b.status, QpStatus::Optimal, "{solver:?} t {t}");
            assert_kkt(&p, &b, "shifted");
            assert!((&b.x - &cold.x).amax() < 1e-8, "{solver:?} t {t}");
            if t > 0 {
                it_plain += a.iterations;
                it_shift += b.iterations;
            }
            p0 += b.x[0];
        }
        assert!(
            it_shift < it_plain,
            "{solver:?}: shifted {it_shift} vs plain {it_plain} iterations"
        );
        eprintln!("{solver:?}: iterations plain {it_plain}, shifted {it_shift}");
    }
}

/// A WBC-like sequence: the dense leading block of `H` and the equality
/// rows change every tick, the inequality rows (on the variables with a
/// diagonal Hessian) do not. The solver that is updated must agree with a
/// fresh one, whichever rows of its transformed constraints it kept.
#[test]
fn partial_matrix_updates_match_a_fresh_setup() {
    let (nd, n, me, mi) = (6, 14, 4, 16);
    let m = me + mi;
    let mut rng = Lcg(0xFACE);
    let g0 = DMatrix::from_fn(nd, nd, |_, _| rng.next());
    let mut a = vec![0.0; m * n];
    for i in 0..me {
        for j in 0..n {
            a[i * n + j] = rng.next();
        }
    }
    for i in 0..mi {
        let j = nd + i % (n - nd);
        a[(me + i) * n + j] = if i < n - nd { 1.0 } else { -1.0 };
    }
    let (mut bu, mut bl) = (vec![0.6; m], vec![-1e30; m]);
    for block_patience in [0, 2] {
        let mut kept = Daqp::new(Settings {
            block_patience,
            ..Default::default()
        });
        for t in 0..40 {
            let phase = t as f64 * 0.1;
            // H: dense block that moves, then a fixed diagonal; every 10th
            // tick one diagonal entry moves too.
            let g = &g0 + DMatrix::from_fn(nd, nd, |i, j| 0.2 * (phase + (i + 2 * j) as f64).sin());
            let hd = &g * g.transpose() + DMatrix::identity(nd, nd);
            let mut h = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] = if i < nd && j < nd {
                        hd[(i, j)]
                    } else if i == j {
                        1.0 + 0.1 * i as f64
                    } else {
                        0.0
                    };
                }
            }
            if t % 10 == 9 {
                h[(n - 1) * n + n - 1] += 0.5;
            }
            for i in 0..me {
                for j in 0..nd {
                    a[i * n + j] += 0.05 * rng.next();
                }
                bu[i] = 0.2 * (phase + i as f64).sin();
                bl[i] = bu[i];
            }
            let f: Vec<f64> = (0..n)
                .map(|i| 3.0 * (phase * 1.3 + i as f64).cos())
                .collect();
            if t == 0 {
                kept.setup(n, m, &h, &f, &a, &bu, &bl).unwrap();
            } else {
                kept.update_matrices(&h, &a).unwrap();
                kept.update_vectors(&f, &bu, &bl).unwrap();
            }
            assert_eq!(kept.solve(), Exit::Optimal, "tick {t}");
            let mut fresh = Daqp::new(Settings {
                block_patience,
                ..Default::default()
            });
            fresh.setup(n, m, &h, &f, &a, &bu, &bl).unwrap();
            assert_eq!(fresh.solve(), Exit::Optimal, "tick {t}");
            for (p, q) in kept.x().iter().zip(fresh.x()) {
                assert!(
                    (p - q).abs() < 1e-9,
                    "block {block_patience} tick {t}: {p} vs {q}"
                );
            }
            let (mut lk, mut lf) = (vec![0.0; m], vec![0.0; m]);
            kept.multipliers(&mut lk);
            fresh.multipliers(&mut lf);
            for (p, q) in lk.iter().zip(&lf) {
                assert!(
                    (p - q).abs() < 1e-7,
                    "block {block_patience} tick {t}: multiplier {p} vs {q}"
                );
            }
        }
    }
}

#[test]
fn bit_comparison_and_finiteness_helpers() {
    use misa_wbc::daqp_rs::{all_finite, same_bits};
    let a: Vec<f64> = (0..37).map(|i| i as f64 * 0.5).collect();
    let mut b = a.clone();
    assert!(same_bits(&a, &b) && all_finite(&a));
    assert!(!same_bits(&a, &b[..36]));
    for k in [0, 15, 16, 36] {
        b[k] += 1e-12;
        assert!(!same_bits(&a, &b), "difference at {k}");
        b[k] = a[k];
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        b[20] = bad;
        assert!(!all_finite(&b));
    }
    assert!(same_bits(&[], &[]) && all_finite(&[]));
}

/// Soft constraints (`Daqp::set_soft`) give the same `x` as the QP with one
/// explicit slack per soft row (`H` block `1/ρ`, `bl - s ≤ a x ≤ bu + s`,
/// `s ≥ 0`), for positive definite and singular `H`, cold and warm.
#[test]
fn soft_constraints_match_explicit_slacks() {
    let mut rng = Lcg(0x5eed_50f7);
    for trial in 0..40 {
        let (n, mh, ms) = (6, 2, 5);
        let singular = trial % 2 == 1;
        let rank = if singular { n - 2 } else { n };
        let g = DMatrix::from_fn(n, rank, |_, _| rng.next());
        let h = &g * g.transpose() + DMatrix::identity(n, n) * if singular { 0.0 } else { 0.1 };
        let mut d_soft = Daqp::new(Settings::default());
        let mut d_expl = Daqp::new(Settings::default());
        let rho: Vec<f64> = (0..ms).map(|_| 0.05 + rng.next().abs()).collect();
        for step in 0..3 {
            let f = DVector::from_fn(n, |_, _| 3.0 * rng.next());
            let a = DMatrix::from_fn(mh + ms, n, |_, _| rng.next());
            let bu: Vec<f64> = (0..mh + ms).map(|_| 0.2 + rng.next().abs()).collect();
            let bl: Vec<f64> = bu.iter().map(|b| -b).collect();
            let rm = |m: &DMatrix<f64>| m.transpose().as_slice().to_vec();
            // Soft form: n variables, rows mh.. soft.
            let m = mh + ms;
            if step == 0 {
                d_soft
                    .setup(n, m, &rm(&h), f.as_slice(), &rm(&a), &bu, &bl)
                    .unwrap();
                let mut w = vec![0.0; mh];
                w.extend(&rho);
                d_soft.set_soft(&w);
            } else {
                d_soft.update_matrices(&rm(&h), &rm(&a)).unwrap();
                d_soft.update_vectors(f.as_slice(), &bu, &bl).unwrap();
            }
            // Explicit form: x = [x; s], rows: hard, a x - s ≤ bu, a x + s ≥ bl, s ≥ 0.
            let ne = n + ms;
            let mut he = DMatrix::zeros(ne, ne);
            he.view_mut((0, 0), (n, n)).copy_from(&h);
            let mut fe = vec![0.0; ne];
            fe[..n].copy_from_slice(f.as_slice());
            for i in 0..ms {
                he[(n + i, n + i)] = 1.0 / rho[i];
            }
            let me = mh + 3 * ms;
            let mut ae = DMatrix::zeros(me, ne);
            let (mut bue, mut ble) = (vec![1e30; me], vec![-1e30; me]);
            for r in 0..mh {
                ae.view_mut((r, 0), (1, n)).copy_from(&a.row(r));
                bue[r] = bu[r];
                ble[r] = bl[r];
            }
            for i in 0..ms {
                let (ru, rl, rs) = (mh + i, mh + ms + i, mh + 2 * ms + i);
                ae.view_mut((ru, 0), (1, n)).copy_from(&a.row(mh + i));
                ae[(ru, n + i)] = -1.0;
                bue[ru] = bu[mh + i];
                ae.view_mut((rl, 0), (1, n)).copy_from(&a.row(mh + i));
                ae[(rl, n + i)] = 1.0;
                ble[rl] = bl[mh + i];
                ae[(rs, n + i)] = 1.0;
                ble[rs] = 0.0;
            }
            if step == 0 {
                d_expl
                    .setup(ne, me, &rm(&he), &fe, &rm(&ae), &bue, &ble)
                    .unwrap();
            } else {
                d_expl.update_matrices(&rm(&he), &rm(&ae)).unwrap();
                d_expl.update_vectors(&fe, &bue, &ble).unwrap();
            }
            let es = d_soft.solve();
            let ee = d_expl.solve();
            assert!(
                es.is_solved() && ee.is_solved(),
                "trial {trial} step {step}: {es:?} {ee:?}"
            );
            // Same objective (x may differ along the null space of a singular H).
            let obj = |x: &[f64]| {
                let x = DVector::from_column_slice(&x[..n]);
                let ax = &a * &x;
                let mut o = 0.5 * (x.transpose() * &h * &x)[(0, 0)] + f.dot(&x);
                for i in 0..ms {
                    let v = (ax[mh + i] - bu[mh + i])
                        .max(bl[mh + i] - ax[mh + i])
                        .max(0.0);
                    o += 0.5 * v * v / rho[i];
                }
                o
            };
            let (os, oe) = (obj(d_soft.x()), obj(d_expl.x()));
            assert!(
                (os - oe).abs() <= 1e-6 * (1.0 + oe.abs()),
                "trial {trial} step {step}: soft {os} explicit {oe}"
            );
            if !singular {
                for k in 0..n {
                    assert!(
                        (d_soft.x()[k] - d_expl.x()[k]).abs() < 1e-6,
                        "trial {trial} step {step} x[{k}]"
                    );
                }
            }
        }
    }
}
