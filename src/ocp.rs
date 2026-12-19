//! Uncondensed finite-horizon OCP with costs 0.5 x'Qx + 0.5 u'Ru + u'Sx + q'x + r'u.
use std::ops::AddAssign;

use nalgebra::{DMatrix, DVector};
#[derive(Clone, Debug)]
pub struct OcpStage {
    pub a: DMatrix<f64>,
    pub b: DMatrix<f64>,
    pub bias: DVector<f64>,
    pub q_matrix: DMatrix<f64>,
    pub r_matrix: DMatrix<f64>,
    pub s_matrix: DMatrix<f64>,
    pub q: DVector<f64>,
    pub r: DVector<f64>,
    /// General constraints lower <= C x + D u <= upper.
    pub c: DMatrix<f64>,
    pub d: DMatrix<f64>,
    pub lower: DVector<f64>,
    pub upper: DVector<f64>,
    pub constant: f64,
}
#[derive(Clone, Debug)]
pub struct OcpProblem {
    pub initial: DVector<f64>,
    pub stages: Vec<OcpStage>,
    // Terminal cost is zero: physical terminal cost is folded into the last stage.
}

/// The OCP as one sparse-structured QP over `z = [u_0; x_1; u_1; x_2; …; u_{N-1}; x_N]`
/// (stage-ordered, so a multistage KKT solver can find the blocks), with
/// `x_0 = initial` substituted. Dense storage; most entries are zero.
#[derive(Clone, Debug)]
pub struct OcpQp {
    pub h: DMatrix<f64>,
    pub c: DVector<f64>,
    pub a_eq: DMatrix<f64>,
    pub b_eq: DVector<f64>,
    pub a_iq: DMatrix<f64>,
    pub b_iq: DVector<f64>,
    /// For each `a_iq` row: (index of the general constraint in stage order,
    /// +1 for its upper side, −1 for its lower side).
    pub iq_rows: Vec<(usize, f64)>,
    /// Constant objective terms (those in `x_0` and `constant`).
    pub constant: f64,
    pub nx: usize,
    pub nu: usize,
}

impl OcpQp {
    /// Controls `[u_0; …; u_{N-1}]` from a QP solution `z`.
    pub fn controls(&self, z: &DVector<f64>) -> DVector<f64> {
        let (nx, nu) = (self.nx, self.nu);
        let n = z.len() / (nx + nu);
        DVector::from_fn(n * nu, |i, _| z[(i / nu) * (nx + nu) + i % nu])
    }
}

/// Build the stage-ordered QP of an OCP (see [`OcpQp`]).
pub fn to_qp(problem: &OcpProblem) -> OcpQp {
    let nx = problem.initial.len();
    let nu = problem.stages[0].r.len();
    let n_st = problem.stages.len();
    let w = nx + nu;
    let nz = n_st * w;
    let x0 = &problem.initial;
    // offsets of u_k and of x_k (k >= 1) in z
    let u_at = |k: usize| k * w;
    let x_at = |k: usize| (k - 1) * w + nu;
    let mut h = DMatrix::zeros(nz, nz);
    let mut c = DVector::zeros(nz);
    let mut constant = 0.0;
    let mut a_eq = DMatrix::zeros(n_st * nx, nz);
    let mut b_eq = DVector::zeros(n_st * nx);
    let mut rows: Vec<(DVector<f64>, f64, (usize, f64))> = Vec::new();
    let mut g_index = 0;
    for (k, s) in problem.stages.iter().enumerate() {
        let (uo, ng) = (u_at(k), s.upper.len());
        h.view_mut((uo, uo), (nu, nu)).add_assign(&s.r_matrix);
        c.rows_mut(uo, nu).add_assign(&s.r);
        constant += s.constant;
        if k == 0 {
            c.rows_mut(uo, nu).add_assign(&(&s.s_matrix * x0));
            constant += 0.5 * x0.dot(&(&s.q_matrix * x0)) + s.q.dot(x0);
        } else {
            let xo = x_at(k);
            h.view_mut((xo, xo), (nx, nx)).add_assign(&s.q_matrix);
            h.view_mut((uo, xo), (nu, nx)).add_assign(&s.s_matrix);
            h.view_mut((xo, uo), (nx, nu))
                .add_assign(&s.s_matrix.transpose());
            c.rows_mut(xo, nx).add_assign(&s.q);
        }
        // x_{k+1} - A x_k - B u_k = bias
        let r0 = k * nx;
        a_eq.view_mut((r0, x_at(k + 1)), (nx, nx))
            .copy_from(&DMatrix::identity(nx, nx));
        a_eq.view_mut((r0, uo), (nx, nu)).copy_from(&(-&s.b));
        let mut rhs = s.bias.clone();
        if k == 0 {
            rhs += &s.a * x0;
        } else {
            a_eq.view_mut((r0, x_at(k)), (nx, nx)).copy_from(&(-&s.a));
        }
        b_eq.rows_mut(r0, nx).copy_from(&rhs);
        // lower <= C x_k + D u_k <= upper
        for j in 0..ng {
            let mut row = DVector::zeros(nz);
            let mut off = 0.0;
            for i in 0..nu {
                row[uo + i] = s.d[(j, i)];
            }
            if k == 0 {
                off = (s.c.row(j) * x0)[0];
            } else {
                for i in 0..nx {
                    row[x_at(k) + i] = s.c[(j, i)];
                }
            }
            if s.upper[j].is_finite() {
                rows.push((row.clone(), s.upper[j] - off, (g_index + j, 1.0)));
            }
            if s.lower[j].is_finite() {
                rows.push((-row, -(s.lower[j] - off), (g_index + j, -1.0)));
            }
        }
        g_index += ng;
    }
    let mut a_iq = DMatrix::zeros(rows.len(), nz);
    let mut b_iq = DVector::zeros(rows.len());
    let mut iq_rows = Vec::with_capacity(rows.len());
    for (i, (row, b, tag)) in rows.into_iter().enumerate() {
        a_iq.row_mut(i).copy_from(&row.transpose());
        b_iq[i] = b;
        iq_rows.push(tag);
    }
    OcpQp {
        h,
        c,
        a_eq,
        b_eq,
        a_iq,
        b_iq,
        iq_rows,
        constant,
        nx,
        nu,
    }
}

/// Solve an OCP with the backend in `config.solver`: [`QpSolver::Hpipm`]
/// uses HPIPM's OCP interface (Riccati), [`QpSolver::Daqp`] with feature
/// `daqp_multistage` DAQP's multistage solver, [`QpSolver::DaqpRs`] /
/// [`QpSolver::DaqpRsBlock`] the crate's structured DAQP port
/// ([`crate::daqp_ocp`]), and every other backend the stage-ordered QP of
/// [`to_qp`]. Returns the controls stacked by stage
/// (`x`) and upper-minus-lower multipliers in stage general-constraint
/// order (`lambda_iq`). Cold solve; see [`solve_ocp_warm`].
pub fn solve_ocp(problem: &OcpProblem, config: &crate::qp::QpConfig) -> crate::qp::QpSolution {
    solve_ocp_dispatch(problem, config, None)
}

/// As [`solve_ocp`], keeping solver state in `workspace` between calls
/// (DAQP multistage and the DAQP port keep their factorisation and working
/// set, shifted one stage as in MPC when that fits better; QP backends as in
/// [`crate::qp::solve_qp_warm`]). HPIPM still solves cold.
pub fn solve_ocp_warm(
    problem: &OcpProblem,
    config: &crate::qp::QpConfig,
    workspace: &mut crate::qp::QpWorkspace,
) -> crate::qp::QpSolution {
    solve_ocp_dispatch(problem, config, Some(workspace))
}

fn solve_ocp_dispatch(
    problem: &OcpProblem,
    config: &crate::qp::QpConfig,
    workspace: Option<&mut crate::qp::QpWorkspace>,
) -> crate::qp::QpSolution {
    match config.solver {
        #[cfg(feature = "hpipm")]
        crate::qp::QpSolver::Hpipm => solve_ocp_hpipm(problem, config),
        #[cfg(feature = "daqp_multistage")]
        crate::qp::QpSolver::Daqp => solve_ocp_daqp(problem, config, workspace),
        crate::qp::QpSolver::DaqpRs | crate::qp::QpSolver::DaqpRsBlock => {
            solve_ocp_daqp_rs(problem, config, workspace)
        }
        _ => solve_ocp_qp(problem, config, workspace),
    }
}

/// The DAQP port on the OCP's least-distance problem from a Riccati
/// recursion ([`crate::daqp_ocp`]), with block exchanges for
/// [`QpSolver::DaqpRsBlock`](crate::qp::QpSolver::DaqpRsBlock). With a
/// workspace, the factorisation, `M` (and `M Mᵀ` once the matrices have
/// stayed the same) and the working set are kept; the working set is moved
/// one stage when that fit the latest solve better (`MISA_DAQP_OCP_SHIFT`
/// = `off` / `always` / `auto`, the default).
fn solve_ocp_daqp_rs(
    problem: &OcpProblem,
    config: &crate::qp::QpConfig,
    workspace: Option<&mut crate::qp::QpWorkspace>,
) -> crate::qp::QpSolution {
    use crate::daqp_ocp::{DaqpOcp, ShiftMode, Stage};
    use crate::daqp_rs::Exit;
    use crate::qp::{QpDiagnostics, QpSolution, QpStatus};
    let n = problem.stages.len();
    let nu = problem.stages.first().map_or(0, |s| s.r.len());
    let ng: usize = problem.stages.iter().map(|s| s.upper.len()).sum();
    let fail = |status: QpStatus, raw: String| QpSolution {
        x: DVector::zeros(n * nu),
        objective: f64::NAN,
        lambda_eq: DVector::zeros(0),
        lambda_iq: DVector::zeros(ng),
        status,
        iterations: 0,
        diagnostics: Some(QpDiagnostics {
            raw_status: raw,
            ..Default::default()
        }),
    };
    let nx = problem.initial.len();
    let shapes_ok = problem.stages.iter().all(|s| {
        let g = s.upper.len();
        s.a.shape() == (nx, nx)
            && s.b.shape() == (nx, nu)
            && s.bias.len() == nx
            && s.q_matrix.shape() == (nx, nx)
            && s.r_matrix.shape() == (nu, nu)
            && s.s_matrix.shape() == (nu, nx)
            && s.q.len() == nx
            && s.r.len() == nu
            && s.c.shape() == (g, nx)
            && s.d.shape() == (g, nu)
            && s.lower.len() == g
    });
    assert!(shapes_ok, "OCP stage dimensions are inconsistent");
    if n == 0
        || nx == 0
        || nu == 0
        || config.max_iters == 0
        || !(config.feasibility_tol.is_finite() && config.feasibility_tol > 0.)
    {
        if let Some(ws) = workspace {
            *ws.daqp_ocp_mut() = None;
        }
        return fail(QpStatus::NumericalFailure, "InvalidInput".into());
    }
    let t0 = std::time::Instant::now();
    static SHIFT: std::sync::OnceLock<ShiftMode> = std::sync::OnceLock::new();
    let shift = *SHIFT.get_or_init(|| match std::env::var("MISA_DAQP_OCP_SHIFT").as_deref() {
        Ok("off") | Ok("0") => ShiftMode::Off,
        Ok("always") | Ok("1") => ShiftMode::Always,
        _ => ShiftMode::Auto,
    });
    let mut local;
    let (solver, persistent): (&mut DaqpOcp, bool) = match workspace {
        Some(ws) => (ws.daqp_ocp_mut().get_or_insert_with(Default::default), true),
        None => {
            local = DaqpOcp::default();
            (&mut local, false)
        }
    };
    solver.shift = shift;
    solver.full_gram = persistent;
    let st = &mut solver.ldp.settings;
    st.primal_tol = config.feasibility_tol;
    st.iter_limit = config.max_iters;
    st.block_patience = if config.solver == crate::qp::QpSolver::DaqpRsBlock {
        2
    } else {
        0
    };
    // Many constraints are violated at once after a horizon shift: adding
    // only the larger violations per block iteration stalls less (tuned on
    // the LIP MPC of examples/ocp_riccati_tune).
    st.block_add_frac = 0.3;
    let stages: Vec<Stage> = problem
        .stages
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
        .collect();
    let conversion_ns = t0.elapsed().as_nanos() as u64;
    let t1 = std::time::Instant::now();
    let res = solver.update(problem.initial.as_slice(), &stages);
    let update_ns = t1.elapsed().as_nanos() as u64;
    let t2 = std::time::Instant::now();
    let exit = match res {
        Ok(()) => solver.solve(),
        Err(e) => e,
    };
    let solve_ns = t2.elapsed().as_nanos() as u64;
    let status = match exit {
        Exit::Optimal | Exit::OptimalInexact => QpStatus::Optimal,
        Exit::IterLimit => QpStatus::MaxIterations,
        Exit::Infeasible => QpStatus::Infeasible,
        _ => QpStatus::NumericalFailure,
    };
    if !exit.is_solved() {
        let mut sol = fail(status, format!("DaqpOcp:{exit:?}"));
        sol.iterations = solver.stats().iterations + solver.stats().block_iterations;
        return sol;
    }
    let x = DVector::from_column_slice(solver.controls());
    let mut lambda = DVector::zeros(ng);
    solver.multipliers(lambda.as_mut_slice());
    let stats = solver.stats();
    let timing = solver.timing();
    let shifted = solver.shifted();
    let objective = rollout_objective(problem, &x, nu);
    QpSolution {
        x,
        objective,
        lambda_eq: DVector::zeros(0),
        lambda_iq: lambda,
        status,
        iterations: stats.iterations + stats.block_iterations,
        diagnostics: Some(QpDiagnostics {
            raw_status: format!(
                "DaqpOcp:{exit:?}:block_iters={}:fallback={}:scans={}:shift={}:mat_ns={}:vec_ns={}:ldp_ns={}:shift_ns={}",
                stats.block_iterations,
                stats.block_fallback,
                stats.scans,
                shifted,
                timing.matrices_ns,
                timing.vectors_ns,
                timing.ldp_ns,
                timing.shift_ns
            ),
            conversion_ns,
            setup_ns: timing.matrices_ns,
            update_ns,
            solve_ns,
            warm_start_used: persistent,
        }),
    }
}

/// Any QP backend on the stage-ordered QP.
fn solve_ocp_qp(
    problem: &OcpProblem,
    config: &crate::qp::QpConfig,
    workspace: Option<&mut crate::qp::QpWorkspace>,
) -> crate::qp::QpSolution {
    let start = std::time::Instant::now();
    let qp = to_qp(problem);
    let conversion_ns = start.elapsed().as_nanos() as u64;
    let eq = (qp.a_eq.nrows() > 0).then_some((&qp.a_eq, &qp.b_eq));
    let iq = (qp.a_iq.nrows() > 0).then_some((&qp.a_iq, &qp.b_iq));
    let mut sol = match workspace {
        Some(ws) => crate::qp::solve_qp_warm(
            &qp.h,
            &qp.c,
            eq.map(|e| e.0),
            eq.map(|e| e.1),
            iq.map(|e| e.0),
            iq.map(|e| e.1),
            None,
            config,
            ws,
        ),
        None => crate::qp::solve_qp(
            &qp.h,
            &qp.c,
            eq.map(|e| e.0),
            eq.map(|e| e.1),
            iq.map(|e| e.0),
            iq.map(|e| e.1),
            None,
            config,
        ),
    };
    let ng: usize = problem.stages.iter().map(|s| s.upper.len()).sum();
    let mut lambda = DVector::zeros(ng);
    for (i, &(g, sign)) in qp.iq_rows.iter().enumerate() {
        if i < sol.lambda_iq.len() {
            lambda[g] += sign * sol.lambda_iq[i];
        }
    }
    sol.x = qp.controls(&sol.x);
    sol.objective += qp.constant;
    sol.lambda_eq = DVector::zeros(0);
    sol.lambda_iq = lambda;
    if let Some(d) = sol.diagnostics.as_mut() {
        d.conversion_ns += conversion_ns;
    }
    sol
}

/// Solve using HPIPM's uncondensed OCP interface. Returns controls stacked by
/// stage, and upper-minus-lower multipliers in stage general-constraint order.
/// The current interface performs a cold solve (no factorization reuse).
#[cfg(feature = "hpipm")]
fn solve_ocp_hpipm(problem: &OcpProblem, config: &crate::qp::QpConfig) -> crate::qp::QpSolution {
    use crate::qp::{QpDiagnostics, QpSolution, QpStatus};
    unsafe extern "C" {
        fn misa_native_ocp(
            n: i32,
            nx: i32,
            nu: i32,
            initial: *const f64,
            stages: *const NativeStage,
            max_iter: i32,
            ftol: f64,
            otol: f64,
            controls: *mut f64,
            multipliers: *mut f64,
            iterations: *mut i32,
            raw: *mut i32,
            times: *mut u64,
        ) -> i32;
    }
    assert!(!problem.stages.is_empty());
    let nx = problem.initial.len();
    let nu = problem.stages[0].r.len();
    let n = problem.stages.len();
    if let Some(bad) = invalid(problem, config, n, nx, nu) {
        return bad;
    }

    let start = std::time::Instant::now();
    let stages = native_stages(problem, nx, nu);
    let mut x = DVector::zeros(n * nu);
    let mut lambda = DVector::zeros(problem.stages.iter().map(|s| s.upper.len()).sum());
    let mut iterations = 0;
    let mut raw = 0;
    let mut times = [0u64; 4];
    let conversion_ns = start.elapsed().as_nanos() as u64;
    let code = unsafe {
        misa_native_ocp(
            n.try_into().unwrap(),
            nx.try_into().unwrap(),
            nu.try_into().unwrap(),
            problem.initial.as_ptr(),
            stages.as_ptr(),
            config.max_iters.try_into().unwrap(),
            config.feasibility_tol,
            config.optimality_tol,
            x.as_mut_ptr(),
            lambda.as_mut_ptr(),
            &mut iterations,
            &mut raw,
            times.as_mut_ptr(),
        )
    };
    let objective = rollout_objective(problem, &x, nu);
    QpSolution {
        x,
        objective,
        lambda_eq: DVector::zeros(0),
        lambda_iq: lambda,
        status: match code {
            0 => QpStatus::Optimal,
            1 => QpStatus::MaxIterations,
            _ => QpStatus::NumericalFailure,
        },
        iterations: iterations.max(0) as usize,
        diagnostics: Some(QpDiagnostics {
            raw_status: format!("HpipmOcp:{raw}"),
            conversion_ns,
            setup_ns: times[1],
            update_ns: 0,
            solve_ns: times[3],
            warm_start_used: false,
        }),
    }
}

#[cfg(any(feature = "hpipm", feature = "daqp_multistage"))]
#[repr(C)]
struct NativeStage {
    a: *const f64,
    b: *const f64,
    bias: *const f64,
    qmat: *const f64,
    rmat: *const f64,
    smat: *const f64,
    q: *const f64,
    r: *const f64,
    c: *const f64,
    d: *const f64,
    lower: *const f64,
    upper: *const f64,
    ng: i32,
}

/// Column-major stage pointers for the native OCP solvers (`problem` must
/// outlive the returned stages).
#[cfg(any(feature = "hpipm", feature = "daqp_multistage"))]
fn native_stages(problem: &OcpProblem, nx: usize, nu: usize) -> Vec<NativeStage> {
    problem
        .stages
        .iter()
        .map(|s| {
            let ng = s.upper.len();
            assert_eq!(s.a.shape(), (nx, nx));
            assert_eq!(s.b.shape(), (nx, nu));
            assert_eq!(s.bias.len(), nx);
            assert_eq!(s.q_matrix.shape(), (nx, nx));
            assert_eq!(s.r_matrix.shape(), (nu, nu));
            assert_eq!(s.s_matrix.shape(), (nu, nx));
            assert_eq!(s.q.len(), nx);
            assert_eq!(s.r.len(), nu);
            assert_eq!(s.c.shape(), (ng, nx));
            assert_eq!(s.d.shape(), (ng, nu));
            assert_eq!(s.lower.len(), ng);
            NativeStage {
                a: s.a.as_ptr(),
                b: s.b.as_ptr(),
                bias: s.bias.as_ptr(),
                qmat: s.q_matrix.as_ptr(),
                rmat: s.r_matrix.as_ptr(),
                smat: s.s_matrix.as_ptr(),
                q: s.q.as_ptr(),
                r: s.r.as_ptr(),
                c: s.c.as_ptr(),
                d: s.d.as_ptr(),
                lower: s.lower.as_ptr(),
                upper: s.upper.as_ptr(),
                ng: ng.try_into().unwrap(),
            }
        })
        .collect()
}

/// Objective of the controls `x` along the rollout from `initial`.
fn rollout_objective(problem: &OcpProblem, x: &DVector<f64>, nu: usize) -> f64 {
    let mut state = problem.initial.clone();
    let mut objective = 0.;
    for (k, s) in problem.stages.iter().enumerate() {
        let u = x.rows(k * nu, nu).into_owned();
        objective += 0.5 * state.dot(&(&s.q_matrix * &state))
            + 0.5 * u.dot(&(&s.r_matrix * &u))
            + u.dot(&(&s.s_matrix * &state))
            + s.q.dot(&state)
            + s.r.dot(&u)
            + s.constant;
        state = &s.a * state + &s.b * u + &s.bias;
    }
    objective
}

/// A failed solution if the problem or the tolerances are not usable.
#[cfg(any(feature = "hpipm", feature = "daqp_multistage"))]
fn invalid(
    problem: &OcpProblem,
    config: &crate::qp::QpConfig,
    n: usize,
    nx: usize,
    nu: usize,
) -> Option<crate::qp::QpSolution> {
    use crate::qp::{QpDiagnostics, QpSolution, QpStatus};
    let finite = problem.initial.iter().all(|v| v.is_finite())
        && problem.stages.iter().all(|s| {
            s.a.iter()
                .chain(s.b.iter())
                .chain(s.bias.iter())
                .chain(s.q_matrix.iter())
                .chain(s.r_matrix.iter())
                .chain(s.s_matrix.iter())
                .chain(s.q.iter())
                .chain(s.r.iter())
                .chain(s.c.iter())
                .chain(s.d.iter())
                .all(|v| v.is_finite())
                && s.lower.iter().chain(s.upper.iter()).all(|v| !v.is_nan())
        });
    if !finite
        || nx == 0
        || nu == 0
        || config.max_iters == 0
        || !config.feasibility_tol.is_finite()
        || config.feasibility_tol <= 0.
        || !config.optimality_tol.is_finite()
        || config.optimality_tol <= 0.
    {
        return Some(QpSolution {
            x: DVector::zeros(n * nu),
            objective: f64::NAN,
            lambda_eq: DVector::zeros(0),
            lambda_iq: DVector::zeros(problem.stages.iter().map(|s| s.upper.len()).sum()),
            status: QpStatus::NumericalFailure,
            iterations: 0,
            diagnostics: Some(QpDiagnostics {
                raw_status: "InvalidInput".into(),
                ..Default::default()
            }),
        });
    }
    None
}

/// DAQP's multistage (Riccati-recursion) dual active-set solver.
#[cfg(feature = "daqp_multistage")]
fn solve_ocp_daqp(
    problem: &OcpProblem,
    config: &crate::qp::QpConfig,
    workspace: Option<&mut crate::qp::QpWorkspace>,
) -> crate::qp::QpSolution {
    use crate::qp::{QpDiagnostics, QpSolution, QpStatus};
    unsafe extern "C" {
        fn misa_native_ocp_daqp(
            n: i32,
            nx: i32,
            nu: i32,
            initial: *const f64,
            stages: *const NativeStage,
            max_iter: i32,
            ftol: f64,
            otol: f64,
            controls: *mut f64,
            multipliers: *mut f64,
            iterations: *mut i32,
            raw: *mut i32,
            times: *mut u64,
            handle: *mut usize,
        ) -> i32;
    }
    assert!(!problem.stages.is_empty());
    let nx = problem.initial.len();
    let nu = problem.stages[0].r.len();
    let n = problem.stages.len();
    if let Some(bad) = invalid(problem, config, n, nx, nu) {
        if let Some(ws) = workspace {
            ws.clear();
        }
        return bad;
    }
    let start = std::time::Instant::now();
    let stages = native_stages(problem, nx, nu);
    let mut x = DVector::zeros(n * nu);
    let mut lambda = DVector::zeros(problem.stages.iter().map(|s| s.upper.len()).sum());
    let (mut iterations, mut raw) = (0, 0);
    let mut times = [0u64; 5];
    let conversion_ns = start.elapsed().as_nanos() as u64;
    let handle = workspace.map_or(std::ptr::null_mut(), |ws| ws.ocp_daqp_handle());
    let code = unsafe {
        misa_native_ocp_daqp(
            n.try_into().unwrap(),
            nx.try_into().unwrap(),
            nu.try_into().unwrap(),
            problem.initial.as_ptr(),
            stages.as_ptr(),
            config.max_iters.try_into().unwrap(),
            config.feasibility_tol,
            config.optimality_tol,
            x.as_mut_ptr(),
            lambda.as_mut_ptr(),
            &mut iterations,
            &mut raw,
            times.as_mut_ptr(),
            handle,
        )
    };
    let objective = rollout_objective(problem, &x, nu);
    QpSolution {
        x,
        objective,
        lambda_eq: DVector::zeros(0),
        lambda_iq: lambda,
        status: match code {
            0 => QpStatus::Optimal,
            1 => QpStatus::MaxIterations,
            2 => QpStatus::Infeasible,
            _ => QpStatus::NumericalFailure,
        },
        iterations: iterations.max(0) as usize,
        diagnostics: Some(QpDiagnostics {
            raw_status: format!("DaqpMultistage:{raw}"),
            conversion_ns,
            setup_ns: times[1],
            update_ns: times[2],
            solve_ns: times[3],
            warm_start_used: times[4] != 0,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qp::{QpConfig, QpSolver, QpStatus, QpWorkspace};

    /// Double integrator, 2 states / 1 input, |u| <= 1 and position <= 0.9
    /// along the horizon, driven from x0 toward 1: constraints are active.
    fn problem(n: usize, x0: f64) -> OcpProblem {
        let dt = 0.1;
        let stage = OcpStage {
            a: DMatrix::from_row_slice(2, 2, &[1., dt, 0., 1.]),
            b: DMatrix::from_row_slice(2, 1, &[0.5 * dt * dt, dt]),
            bias: DVector::zeros(2),
            q_matrix: DMatrix::from_diagonal(&DVector::from_vec(vec![10., 0.1])),
            r_matrix: DMatrix::from_element(1, 1, 0.01),
            s_matrix: DMatrix::zeros(1, 2),
            q: DVector::from_vec(vec![-10., 0.]),
            r: DVector::zeros(1),
            c: DMatrix::from_row_slice(2, 2, &[0., 0., 1., 0.]),
            d: DMatrix::from_row_slice(2, 1, &[1., 0.]),
            lower: DVector::from_vec(vec![-1., f64::NEG_INFINITY]),
            upper: DVector::from_vec(vec![1., 0.9]),
            constant: 0.,
        };
        OcpProblem {
            initial: DVector::from_vec(vec![x0, 0.]),
            stages: vec![stage; n],
        }
    }

    fn backends() -> Vec<QpSolver> {
        #[allow(unused_mut)]
        let mut v = vec![QpSolver::ActiveSet];
        #[cfg(feature = "clarabel")]
        v.push(QpSolver::Clarabel);
        #[cfg(feature = "hpipm")]
        v.push(QpSolver::Hpipm);
        #[cfg(feature = "daqp")]
        v.push(QpSolver::Daqp);
        v.extend([QpSolver::DaqpRs, QpSolver::DaqpRsBlock]);
        #[cfg(feature = "piqp")]
        v.extend([QpSolver::PiqpSparse, QpSolver::PiqpMultistage]);
        #[cfg(feature = "qpswift")]
        v.push(QpSolver::Qpswift);
        v
    }

    #[test]
    fn every_backend_agrees_on_the_controls_and_multipliers() {
        let p = problem(20, 0.0);
        let cfg = |solver| QpConfig {
            solver,
            feasibility_tol: 1e-9,
            optimality_tol: 1e-9,
            max_iters: 1000,
            ..Default::default()
        };
        let reference = solve_ocp(&p, &cfg(QpSolver::ActiveSet));
        assert_eq!(reference.status, QpStatus::Optimal);
        assert!(
            reference.lambda_iq.amax() > 1e-3,
            "constraints should be active"
        );
        for s in backends() {
            let sol = solve_ocp(&p, &cfg(s));
            assert_eq!(sol.status, QpStatus::Optimal, "{s:?}: {sol:?}");
            assert!((&sol.x - &reference.x).amax() < 1e-5, "{s:?}: {:?}", sol.x);
            assert!(
                (&sol.lambda_iq - &reference.lambda_iq).amax() < 1e-4,
                "{s:?}: {:?} vs {:?}",
                sol.lambda_iq,
                reference.lambda_iq
            );
            assert!((sol.objective - reference.objective).abs() < 1e-6, "{s:?}");
        }
    }

    #[test]
    fn warm_receding_horizon_matches_cold() {
        for s in backends() {
            let cfg = QpConfig {
                solver: s,
                feasibility_tol: 1e-9,
                optimality_tol: 1e-9,
                max_iters: 1000,
                ..Default::default()
            };
            let mut ws = QpWorkspace::new();
            for k in 0..8 {
                let p = problem(20, 0.1 * k as f64);
                let cold = solve_ocp(&p, &cfg);
                let warm = solve_ocp_warm(&p, &cfg, &mut ws);
                assert_eq!(warm.status, QpStatus::Optimal, "{s:?} tick {k}");
                assert!((&cold.x - &warm.x).amax() < 1e-6, "{s:?} tick {k}");
            }
        }
    }
}
