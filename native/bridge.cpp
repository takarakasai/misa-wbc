#include <cstdlib>
#include <Eigen/Dense>
#include <chrono>
#include <vector>
#include <cstring>
#include <cmath>
#include <memory>
#ifdef MISA_PROXQP
#include <proxsuite/proxqp/dense/dense.hpp>
#endif
#ifdef MISA_EIQUADPROG
#include <eiquadprog/eiquadprog-fast.hpp>
#endif
#ifdef MISA_QPOASES
#include <qpOASES.hpp>
#endif
#ifdef MISA_OSQP
#include <osqp.h>
#undef MAX_ITER
#endif
#ifdef MISA_HPIPM
extern "C" {
#include <hpipm_d_dense_qp_dim.h>
#include <hpipm_d_dense_qp.h>
#include <hpipm_d_dense_qp_sol.h>
#include <hpipm_d_dense_qp_ipm.h>
}
#endif
#ifdef MISA_DAQP
extern "C" {
#include <daqp/include/api.h>
#include <daqp/include/utils.h>
}
#include <cstdlib>
// Persistent DAQP model. DAQP keeps pointers into the problem data, so the
// data is owned here and overwritten in place on each tick.
struct DaqpState {
  DAQPWorkspace work{}; DAQPSettings settings{}; DAQPProblem qp{};
  std::vector<double> h,f,a,bu,bl; std::vector<int> sense; bool ready=false;
  ~DaqpState(){if(ready){work.settings=nullptr;free_daqp_workspace(&work);free_daqp_ldp(&work);}}
};
#endif
#ifdef MISA_ELASTIQP
#include <elastiqp/das.hpp>
#endif
#ifdef MISA_PIQP
#include <piqp/piqp.hpp>
#include <Eigen/Sparse>
#endif
#ifdef MISA_QPSWIFT
// native/qpswift_shim.c (qpSWIFT's own headers stay out of this file).
extern "C" int misa_qpswift_solve(int n,int me,int mi,const double* h,const double* g,const double* ae,const double* be,const double* ci,const double* ui,int max_iter,double ftol,double otol,long* perm,int perm_cap,int* perm_len,double* x,double* y,double* z,int* iterations,uint64_t* setup_ns,uint64_t* solve_ns);
#endif
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Clock = std::chrono::steady_clock;
static uint64_t ns(Clock::time_point t) {return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();}
struct NativeContext {
 int backend=-1,n=0,me=0,mi=0;
#ifdef MISA_PROXQP
 std::unique_ptr<proxsuite::proxqp::dense::QP<double>> prox;
#endif
#ifdef MISA_QPOASES
 std::unique_ptr<qpOASES::SQProblem> qpo;
 Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> old_h,old_a;
#endif
#ifdef MISA_OSQP
 OSQPWorkspace* osqp=nullptr;
 ~NativeContext(){if(osqp)osqp_cleanup(osqp);}
#endif
#ifdef MISA_ELASTIQP
 std::unique_ptr<elastiqp::das::Solver> elq; Mat elq_h,elq_a,elq_c;
#endif
#ifdef MISA_PIQP
 std::unique_ptr<piqp::DenseSolver<double>> piqp_dense;
 std::unique_ptr<piqp::SparseSolver<double>> piqp_sparse;
 std::vector<int> piqp_pattern;
#endif
#ifdef MISA_DAQP
 std::unique_ptr<DaqpState> daqp;
#endif
#ifdef MISA_QPSWIFT
 std::vector<long> qpswift_perm; int qpswift_perm_len=0;
#endif
};
extern "C" void misa_native_free(uintptr_t context) noexcept {delete reinterpret_cast<NativeContext*>(context);}
// All matrices cross the ABI in column-major layout. Multipliers use
// H*x+g+Aeq^T*y+Aiq^T*z=0, z>=0 for Aiq*x<=biq.
extern "C" int misa_native_qp(int backend,int n,int me,int mi,const double* hp,const double* gp,const double* aep,const double* bep,const double* aip,const double* bip,int max_iter,double ftol,double otol,int warm,double* xp,double* yp,double* zp,int* iterations,int* raw,uint64_t* times,uintptr_t* handle) noexcept {
  try {
    NativeContext local;NativeContext* ctx=&local;
    if(handle){ctx=reinterpret_cast<NativeContext*>(*handle);if(ctx && (ctx->backend!=backend || ctx->n!=n || ctx->me!=me || ctx->mi!=mi)){delete ctx;ctx=nullptr;*handle=0;}if(!ctx){ctx=new NativeContext;ctx->backend=backend;ctx->n=n;ctx->me=me;ctx->mi=mi;*handle=reinterpret_cast<uintptr_t>(ctx);}}
    auto t=Clock::now();
    Mat H=Eigen::Map<const Mat>(hp,n,n), A=Eigen::Map<const Mat>(aep,me,n), C=Eigen::Map<const Mat>(aip,mi,n);
    Vec g=Eigen::Map<const Vec>(gp,n), b=Eigen::Map<const Vec>(bep,me), u=Eigen::Map<const Vec>(bip,mi);
    Eigen::Map<Vec> x(xp,n), y(yp,me), z(zp,mi);
    times[0]=ns(t); t=Clock::now();
#ifdef MISA_PROXQP
    if (backend==0) {
      bool reused=bool(ctx->prox);
      if(!reused)ctx->prox=std::make_unique<proxsuite::proxqp::dense::QP<double>>(n,me,mi);
      auto &qp=*ctx->prox;times[4]=(reused||warm)?1:0;
      qp.settings.eps_abs=std::min(ftol,otol); qp.settings.eps_rel=0; qp.settings.check_duality_gap=true;qp.settings.eps_duality_gap_abs=otol;qp.settings.eps_duality_gap_rel=0; qp.settings.max_iter=max_iter; qp.settings.verbose=false;
      Vec lower=Vec::Constant(mi,-std::numeric_limits<double>::infinity());
      if(reused){qp.settings.initial_guess=proxsuite::proxqp::InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;qp.update(H,g,A,b,C,lower,u,true);times[2]=ns(t);}else{qp.init(H,g,A,b,C,lower,u);times[1]=ns(t);}
      t=Clock::now();
      if(warm && !reused) qp.solve(Vec(x),Vec(y),Vec(z)); else qp.solve();
      times[3]=ns(t); x=qp.results.x; y=qp.results.y; z=qp.results.z;
      *iterations=qp.results.info.iter; *raw=int(qp.results.info.status);
      using namespace proxsuite::proxqp;
      return qp.results.info.status==QPSolverOutput::PROXQP_SOLVED?0:qp.results.info.status==QPSolverOutput::PROXQP_MAX_ITER_REACHED?1:qp.results.info.status==QPSolverOutput::PROXQP_PRIMAL_INFEASIBLE?2:3;
    }
#endif
#ifdef MISA_EIQUADPROG
    if(backend==1) {
      eiquadprog::solvers::EiquadprogFast qp; qp.reset(n,me,mi); qp.setMaxIter(max_iter);
      Mat ce=-A, ci=-C; Vec result(n); times[1]=ns(t); t=Clock::now();
      auto status=qp.solve_quadprog(H,g,ce,b,ci,u,result); times[3]=ns(t);
      x=result; y.setZero(); z.setZero(); *raw=int(status); *iterations=qp.getIteratios();
      auto active=qp.getActiveSet(); auto dual=qp.getLagrangeMultipliers();
      for(size_t k=0;k<qp.getActiveSetSize();++k) { int j=active[k]; if(j<0 && -j-1<me) y[-j-1]=dual[k]; else if(j>=0 && j<mi) z[j]=dual[k]; }
      return *raw==0?0:*raw==3?1:*raw==1?2:3;
    }
#endif
#ifdef MISA_QPOASES
    if(backend==2) {
      using namespace qpOASES;
      Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> hr=H, ar(me+mi,n); ar.topRows(me)=A; ar.bottomRows(mi)=C;
      Vec lo(me+mi),up(me+mi); lo.head(me)=b;lo.tail(mi).setConstant(-INFTY); up.head(me)=b;up.tail(mi)=u;
      bool reused=bool(ctx->qpo);if(!reused)ctx->qpo=std::make_unique<SQProblem>(n,me+mi);auto &qp=*ctx->qpo;times[4]=reused?1:0; Options opt;
      // Preset from MISA_QPOASES_OPTIONS: reliable (default, the original setting), default or mpc.
      {static const char* preset=std::getenv("MISA_QPOASES_OPTIONS");if(preset&&!std::strcmp(preset,"mpc"))opt.setToMPC();else if(preset&&!std::strcmp(preset,"default"))opt.setToDefault();else opt.setToReliable();}opt.printLevel=PL_NONE;opt.terminationTolerance=std::min(ftol,otol);opt.boundTolerance=ftol;qp.setOptions(opt);
      int_t nw=max_iter;times[1]=ns(t);t=Clock::now();
      auto status=reused?qp.hotstart(hr.data(),g.data(),ar.data(),nullptr,nullptr,lo.data(),up.data(),nw):qp.init(hr.data(),g.data(),ar.data(),nullptr,nullptr,lo.data(),up.data(),nw); times[3]=ns(t);
      ctx->old_h=std::move(hr);ctx->old_a=std::move(ar);
      qp.getPrimalSolution(xp); Vec dual(n+me+mi);qp.getDualSolution(dual.data()); y=-dual.segment(n,me);z=-dual.tail(mi);
      *raw=int(status);*iterations=nw;
      return status==SUCCESSFUL_RETURN?0:status==RET_MAX_NWSR_REACHED?1:qp.isInfeasible()?2:3;
    }
#endif
#ifdef MISA_OSQP
    if(backend==3) {
      int m=me+mi; std::vector<c_int> pp(n+1),pi,ap(n+1),ai; std::vector<c_float> pv,av;
      for(int j=0;j<n;++j) { pp[j]=pi.size();for(int i=0;i<=j;++i) {pi.push_back(i);pv.push_back(H(i,j));} ap[j]=ai.size();for(int i=0;i<m;++i) {double v=i<me?A(i,j):C(i-me,j);{ai.push_back(i);av.push_back(v);}} }pp[n]=pi.size();ap[n]=ai.size();
      csc P={c_int(pv.size()),n,n,pp.data(),pi.data(),pv.data(),-1}, AA={c_int(av.size()),m,n,ap.data(),ai.data(),av.data(),-1};
      Vec lo(m),up(m);lo.head(me)=b;lo.tail(mi).setConstant(-OSQP_INFTY);up.head(me)=b;up.tail(mi)=u;
      OSQPData data;data.n=n;data.m=m;data.P=&P;data.A=&AA;data.q=g.data();data.l=lo.data();data.u=up.data();OSQPSettings settings;osqp_set_default_settings(&settings);settings.verbose=0;settings.eps_abs=std::min(ftol,otol);settings.eps_rel=0;settings.max_iter=max_iter;settings.polish=1;
      bool reused=ctx->osqp!=nullptr;times[4]=(reused||warm)?1:0;OSQPWorkspace* qp=ctx->osqp;
      if(reused){*raw=osqp_update_P_A(qp,pv.data(),nullptr,pv.size(),av.data(),nullptr,av.size());*raw|=osqp_update_lin_cost(qp,g.data());*raw|=osqp_update_bounds(qp,lo.data(),up.data());osqp_update_eps_abs(qp,std::min(ftol,otol));osqp_update_max_iter(qp,max_iter);times[2]=ns(t);}
      else{*raw=osqp_setup(&qp,&data,&settings);ctx->osqp=qp;times[1]=ns(t);}
      if(*raw)return 3;
      if(warm && !reused){Vec dual(m);dual.head(me)=y;dual.tail(mi)=z;osqp_warm_start(qp,xp,dual.data());}
      t=Clock::now();osqp_solve(qp);times[3]=ns(t);
      x=Eigen::Map<Vec>(qp->solution->x,n);y=Eigen::Map<Vec>(qp->solution->y,me);z=Eigen::Map<Vec>(qp->solution->y+me,mi);*raw=qp->info->status_val;*iterations=qp->info->iter;
      return *raw==OSQP_SOLVED?0:*raw==OSQP_MAX_ITER_REACHED?1:(*raw==OSQP_PRIMAL_INFEASIBLE || *raw==OSQP_DUAL_INFEASIBLE)?2:3;
    }
#endif
#ifdef MISA_HPIPM
    if(backend==4) {
      d_dense_qp_dim dim; std::vector<char> dm(d_dense_qp_dim_memsize());d_dense_qp_dim_create(&dim,dm.data());d_dense_qp_dim_set_all(n,me,0,mi,0,&dim);
      d_dense_qp qp;std::vector<char> qm(d_dense_qp_memsize(&dim));d_dense_qp_create(&dim,&qp,qm.data());
      d_dense_qp_set_H(H.data(),&qp);d_dense_qp_set_g(g.data(),&qp);d_dense_qp_set_A(A.data(),&qp);d_dense_qp_set_b(b.data(),&qp);d_dense_qp_set_C(C.data(),&qp);Vec lower=Vec::Constant(mi,-1e30),mask=Vec::Zero(mi);d_dense_qp_set_lg(lower.data(),&qp);d_dense_qp_set_ug(u.data(),&qp);d_dense_qp_set_lg_mask(mask.data(),&qp);
      d_dense_qp_sol sol;std::vector<char> sm(d_dense_qp_sol_memsize(&dim));d_dense_qp_sol_create(&dim,&sol,sm.data());
      d_dense_qp_ipm_arg arg;std::vector<char> am(d_dense_qp_ipm_arg_memsize(&dim));d_dense_qp_ipm_arg_create(&dim,&arg,am.data());d_dense_qp_ipm_arg_set_default(ROBUST,&arg);d_dense_qp_ipm_arg_set_iter_max(&max_iter,&arg);d_dense_qp_ipm_arg_set_tol_stat(&otol,&arg);d_dense_qp_ipm_arg_set_tol_eq(&ftol,&arg);d_dense_qp_ipm_arg_set_tol_ineq(&ftol,&arg);d_dense_qp_ipm_arg_set_tol_comp(&otol,&arg);
      d_dense_qp_ipm_ws ws;std::vector<char> wm(d_dense_qp_ipm_ws_memsize(&dim,&arg));d_dense_qp_ipm_ws_create(&dim,&arg,&ws,wm.data());times[1]=ns(t);t=Clock::now();d_dense_qp_ipm_solve(&qp,&sol,&arg,&ws);times[3]=ns(t);
      d_dense_qp_sol_get_v(&sol,xp);d_dense_qp_sol_get_pi(&sol,yp);y=-y;d_dense_qp_sol_get_lam_ug(&sol,zp);d_dense_qp_ipm_get_status(&ws,raw);d_dense_qp_ipm_get_iter(&ws,iterations);return *raw==0?0:*raw==1?1:3;
    }
#endif
#ifdef MISA_DAQP
    if(backend==5) {
      // min 1/2 x'Hx + g'x  s.t.  bl <= [A; C] x <= bu, equality rows immutable-active.
      // DAQP takes row-major H and A; its multipliers are positive at an upper bound,
      // which is this bridge's sign for both y and z.
      int m=me+mi;
      std::vector<double> h(size_t(n)*n),a(size_t(m)*n),bu(m),bl(m); std::vector<int> sense(m,0);
      for(int i=0;i<n;++i)for(int j=0;j<n;++j)h[size_t(i)*n+j]=H(i,j);
      for(int i=0;i<m;++i){for(int j=0;j<n;++j)a[size_t(i)*n+j]=i<me?A(i,j):C(i-me,j);
        if(i<me){bu[i]=bl[i]=b[i];sense[i]=DAQP_ACTIVE|DAQP_IMMUTABLE;}else{bu[i]=u[i-me];bl[i]=-DAQP_INF;}}
      std::vector<double> lam(m);DAQPResult res{};res.x=xp;res.lam=lam.data();
      auto apply=[&](DAQPSettings& st){daqp_default_settings(&st);st.primal_tol=ftol;st.iter_limit=max_iter;};
      if(!handle){
        DAQPSettings st;apply(st);
        DAQPProblem qp{n,m,0,h.data(),g.data(),a.data(),bu.data(),bl.data(),sense.data(),nullptr,0,0};
        times[1]=ns(t);t=Clock::now();daqp_quadprog(&res,&qp,&st);times[3]=ns(t);
      } else {
        auto &st=ctx->daqp;bool reused=st&&st->ready;times[4]=reused?1:0;
        if(reused){
          int mask=DAQP_UPDATE_v|DAQP_UPDATE_d;
          if(h!=st->h){mask|=DAQP_UPDATE_Rinv;std::copy(h.begin(),h.end(),st->h.begin());}
          if(a!=st->a){mask|=DAQP_UPDATE_M;std::copy(a.begin(),a.end(),st->a.begin());}
          std::copy(g.data(),g.data()+n,st->f.begin());std::copy(bu.begin(),bu.end(),st->bu.begin());std::copy(bl.begin(),bl.end(),st->bl.begin());
          // A new LDP clears DAQP's working set; keep its constraint states (equalities stay immutable).
          if(mask&(DAQP_UPDATE_Rinv|DAQP_UPDATE_M)){st->qp.sense=st->work.sense;mask|=DAQP_UPDATE_sense;}
          apply(st->settings);
          int flag=daqp_update_ldp(mask,&st->work,&st->qp);times[2]=ns(t);
          if(flag<0){ctx->daqp.reset();*raw=flag;*iterations=0;x.setZero();y.setZero();z.setZero();return flag==DAQP_EXIT_INFEASIBLE?2:3;}
        } else {
          st=std::make_unique<DaqpState>();st->h=h;st->f.assign(g.data(),g.data()+n);st->a=a;st->bu=bu;st->bl=bl;st->sense=sense;
          apply(st->settings);st->work.settings=&st->settings;
          st->qp=DAQPProblem{n,m,0,st->h.data(),st->f.data(),st->a.data(),st->bu.data(),st->bl.data(),st->sense.data(),nullptr,0,0};
          int flag=setup_daqp(&st->qp,&st->work,nullptr);times[1]=ns(t);
          if(flag<0){st.reset();*raw=flag;*iterations=0;x.setZero();y.setZero();z.setZero();return flag==DAQP_EXIT_INFEASIBLE?2:3;}
          st->ready=true;
        }
        t=Clock::now();daqp_solve(&res,&st->work);times[3]=ns(t);
      }
      y=Eigen::Map<Vec>(lam.data(),me);z=Eigen::Map<Vec>(lam.data()+me,mi);
      *raw=res.exitflag;*iterations=res.iter;
      int code=res.exitflag==DAQP_EXIT_OPTIMAL?0:res.exitflag==DAQP_EXIT_ITERLIMIT?1:res.exitflag==DAQP_EXIT_INFEASIBLE?2:3;
      if(code!=0 && handle) ctx->daqp.reset();
      return code;
    }
#endif
#ifdef MISA_ELASTIQP
    if(backend==6) {
      // Elastic l1 inequalities with a large penalty: the hard QP's solution
      // whenever it is feasible (penalty above every multiplier); otherwise
      // the least-violating point, reported as infeasible.
      static const double penalty=[]{const char* v=std::getenv("MISA_ELASTIQP_PENALTY");return v?std::atof(v):1e6;}();
      auto &st=ctx->elq;std::unique_ptr<elastiqp::das::Solver> local_solver;
      bool reused=handle&&st;times[4]=reused?1:0;
      elastiqp::das::Solver* qp;
      if(reused){qp=st.get();
        if(ctx->elq_h!=H){qp->set_Q(H);ctx->elq_h=H;} if(ctx->elq_a!=A){qp->set_A(A);ctx->elq_a=A;} if(ctx->elq_c!=C){qp->set_G(C);ctx->elq_c=C;}
        qp->set_q(g);qp->set_b(b);qp->set_h(u);times[2]=ns(t);
      } else {
        auto made=std::make_unique<elastiqp::das::Solver>();made->setup(H,g,A,b,C,u,Vec::Constant(mi,penalty));
        if(handle){st=std::move(made);qp=st.get();ctx->elq_h=H;ctx->elq_a=A;ctx->elq_c=C;}else{local_solver=std::move(made);qp=local_solver.get();}
        times[1]=ns(t);
      }
      qp->settings.eps_abs=std::min(ftol,otol);qp->settings.eps_rel=0;qp->settings.max_iter=max_iter;
      t=Clock::now();const auto& sol=qp->solve();times[3]=ns(t);
      x=sol.x;y=sol.y;z=sol.z;*iterations=sol.iters;*raw=int(sol.status);
      if(sol.status==elastiqp::Status::kSolved){double tmax=sol.t.size()?sol.t.maxCoeff():0.;if(tmax>ftol){*raw=100;return 2;}return 0;}
      if(handle)st.reset();
      return sol.status==elastiqp::Status::kMaxIter?1:sol.status==elastiqp::Status::kInfeasible?2:3;
    }
#endif
#ifdef MISA_PIQP
    if(backend==7) {
      auto &st=ctx->piqp_dense;std::unique_ptr<piqp::DenseSolver<double>> local_solver;
      bool reused=handle&&st;times[4]=reused?1:0;piqp::DenseSolver<double>* qp;
      auto apply=[&](piqp::DenseSolver<double>& s){auto &o=s.settings();o.eps_abs=std::min(ftol,otol);o.eps_rel=0;o.eps_duality_gap_abs=otol;o.eps_duality_gap_rel=0;o.max_iter=max_iter;o.verbose=false;};
      if(reused){qp=st.get();apply(*qp);qp->update(H,g,A,b,C,piqp::nullopt,u);times[2]=ns(t);}
      else{auto made=std::make_unique<piqp::DenseSolver<double>>();apply(*made);made->setup(H,g,A,b,C,piqp::nullopt,u);
        if(handle){st=std::move(made);qp=st.get();}else{local_solver=std::move(made);qp=local_solver.get();}times[1]=ns(t);}
      t=Clock::now();auto status=qp->solve();times[3]=ns(t);
      const auto& r=qp->result();x=r.x;y=r.y;z=r.z_u-r.z_l;*iterations=int(r.info.iter);*raw=int(status);
      if(status!=piqp::PIQP_SOLVED&&handle)st.reset();
      return status==piqp::PIQP_SOLVED?0:status==piqp::PIQP_MAX_ITER_REACHED?1:(status==piqp::PIQP_PRIMAL_INFEASIBLE||status==piqp::PIQP_DUAL_INFEASIBLE)?2:3;
    }
    if(backend==8||backend==9) {
      // Sparse PIQP on the nonzeros of the dense data (P: upper triangle).
      // 9 uses the multistage KKT solver, which finds the block (stage)
      // structure of a QP whose variables are ordered stage by stage.
      using SpMat=Eigen::SparseMatrix<double,Eigen::ColMajor,int>;
      Mat Hu=H.triangularView<Eigen::Upper>();SpMat P=Hu.sparseView(),As=A.sparseView(),Cs=C.sparseView();
      P.makeCompressed();As.makeCompressed();Cs.makeCompressed();
      std::vector<int> pattern;for(const SpMat* m:{&P,&As,&Cs}){pattern.push_back(-1);pattern.insert(pattern.end(),m->outerIndexPtr(),m->outerIndexPtr()+m->outerSize()+1);pattern.insert(pattern.end(),m->innerIndexPtr(),m->innerIndexPtr()+m->nonZeros());}
      auto &st=ctx->piqp_sparse;std::unique_ptr<piqp::SparseSolver<double>> local_solver;
      bool reused=handle&&st&&ctx->piqp_pattern==pattern;times[4]=reused?1:0;piqp::SparseSolver<double>* qp;
      auto apply=[&](piqp::SparseSolver<double>& s){auto &o=s.settings();o.eps_abs=std::min(ftol,otol);o.eps_rel=0;o.eps_duality_gap_abs=otol;o.eps_duality_gap_rel=0;o.max_iter=max_iter;o.verbose=false;o.kkt_solver=backend==9?piqp::KKTSolver::sparse_multistage:piqp::KKTSolver::sparse_ldlt;};
      if(reused){qp=st.get();apply(*qp);qp->update(P,g,As,b,Cs,piqp::nullopt,u);times[2]=ns(t);}
      else{auto made=std::make_unique<piqp::SparseSolver<double>>();apply(*made);made->setup(P,g,As,b,Cs,piqp::nullopt,u);
        if(handle){st=std::move(made);qp=st.get();ctx->piqp_pattern=std::move(pattern);}else{local_solver=std::move(made);qp=local_solver.get();}times[1]=ns(t);}
      t=Clock::now();auto status=qp->solve();times[3]=ns(t);
      const auto& r=qp->result();x=r.x;y=r.y;z=r.z_u-r.z_l;*iterations=int(r.info.iter);*raw=int(status);
      if(status!=piqp::PIQP_SOLVED&&handle)st.reset();
      return status==piqp::PIQP_SOLVED?0:status==piqp::PIQP_MAX_ITER_REACHED?1:(status==piqp::PIQP_PRIMAL_INFEASIBLE||status==piqp::PIQP_DUAL_INFEASIBLE)?2:3;
    }
#endif
#ifdef MISA_QPSWIFT
    if(backend==10) {
      // qpSWIFT sparse primal-dual IPM: no warm start, full setup per call.
      // A workspace only keeps the AMD ordering of the KKT matrix.
      long* perm=nullptr;int cap=0,scratch=0;int* len=&scratch;
      if(handle){ctx->qpswift_perm.resize(size_t(n)+me+std::max(mi,1));perm=ctx->qpswift_perm.data();cap=int(ctx->qpswift_perm.size());len=&ctx->qpswift_perm_len;}
      times[4]=0;
      int flag=misa_qpswift_solve(n,me,mi,hp,gp,aep,bep,aip,bip,max_iter,ftol,otol,perm,cap,len,xp,yp,zp,iterations,&times[1],&times[3]);
      *raw=flag;
      if(flag<0)return 2;
      return flag==0?0:flag==2?1:3;
    }
#endif
    *raw=-999;return 3;
  } catch(...) { *raw=-998;return 3; }
}
// One stage of misa-wbc's OcpProblem (column-major matrices).
struct MisaOcpStage {const double *a,*b,*bias,*qmat,*rmat,*smat,*q,*r,*c,*d,*lower,*upper;int ng;};
#ifdef MISA_HPIPM
extern "C" {
#include <hpipm_d_ocp_qp_dim.h>
#include <hpipm_d_ocp_qp.h>
#include <hpipm_d_ocp_qp_sol.h>
#include <hpipm_d_ocp_qp_ipm.h>
}
extern "C" int misa_native_ocp(int N,int nx,int nu,const double* initial,const MisaOcpStage* stages,int max_iter,double ftol,double otol,double* controls,double* multipliers,int* iterations,int* raw,uint64_t* times) noexcept {
 try {
  auto t=Clock::now();
  d_ocp_qp_dim dim;std::vector<char> dm(d_ocp_qp_dim_memsize(N));d_ocp_qp_dim_create(N,&dim,dm.data());
  for(int k=0;k<=N;++k){d_ocp_qp_dim_set_nx(k,nx,&dim);d_ocp_qp_dim_set_nu(k,k<N?nu:0,&dim);d_ocp_qp_dim_set_ng(k,k<N?stages[k].ng:0,&dim);d_ocp_qp_dim_set_nbx(k,k==0?nx:0,&dim);}
  d_ocp_qp qp;std::vector<char> qm(d_ocp_qp_memsize(&dim));d_ocp_qp_create(&dim,&qp,qm.data());d_ocp_qp_set_all_zero(&qp);
  std::vector<int> idx(nx);for(int j=0;j<nx;++j)idx[j]=j;
  d_ocp_qp_set_idxbx(0,idx.data(),&qp);d_ocp_qp_set_lbx(0,const_cast<double*>(initial),&qp);d_ocp_qp_set_ubx(0,const_cast<double*>(initial),&qp);
  for(int k=0;k<N;++k){auto &s=stages[k];
#define SET(name,field) d_ocp_qp_set_##name(k,const_cast<double*>(s.field),&qp)
   SET(A,a);SET(B,b);SET(b,bias);SET(Q,qmat);SET(R,rmat);SET(S,smat);SET(q,q);SET(r,r);SET(C,c);SET(D,d);
#undef SET
   Vec lower(s.ng),upper(s.ng),lm=Vec::Ones(s.ng),um=Vec::Ones(s.ng);
   for(int j=0;j<s.ng;++j){lower[j]=std::isfinite(s.lower[j])?s.lower[j]:-1e30;upper[j]=std::isfinite(s.upper[j])?s.upper[j]:1e30;if(!std::isfinite(s.lower[j]))lm[j]=0;if(!std::isfinite(s.upper[j]))um[j]=0;}
   d_ocp_qp_set_lg(k,lower.data(),&qp);d_ocp_qp_set_ug(k,upper.data(),&qp);d_ocp_qp_set_lg_mask(k,lm.data(),&qp);d_ocp_qp_set_ug_mask(k,um.data(),&qp);
  }
  d_ocp_qp_sol sol;std::vector<char> sm(d_ocp_qp_sol_memsize(&dim));d_ocp_qp_sol_create(&dim,&sol,sm.data());
  d_ocp_qp_ipm_arg arg;std::vector<char> am(d_ocp_qp_ipm_arg_memsize(&dim));d_ocp_qp_ipm_arg_create(&dim,&arg,am.data());d_ocp_qp_ipm_arg_set_default(ROBUST,&arg);int ric=0;d_ocp_qp_ipm_arg_set_ric_alg(&ric,&arg);d_ocp_qp_ipm_arg_set_iter_max(&max_iter,&arg);d_ocp_qp_ipm_arg_set_tol_stat(&otol,&arg);d_ocp_qp_ipm_arg_set_tol_eq(&ftol,&arg);d_ocp_qp_ipm_arg_set_tol_ineq(&ftol,&arg);d_ocp_qp_ipm_arg_set_tol_comp(&otol,&arg);
  d_ocp_qp_ipm_ws ws;std::vector<char> wm(d_ocp_qp_ipm_ws_memsize(&dim,&arg));d_ocp_qp_ipm_ws_create(&dim,&arg,&ws,wm.data());times[1]=ns(t);t=Clock::now();d_ocp_qp_ipm_solve(&qp,&sol,&arg,&ws);times[3]=ns(t);
  int offset=0;for(int k=0;k<N;++k){d_ocp_qp_sol_get_u(k,&sol,controls+k*nu);Vec lo(stages[k].ng),up(stages[k].ng);d_ocp_qp_sol_get_lam_lg(k,&sol,lo.data());d_ocp_qp_sol_get_lam_ug(k,&sol,up.data());Eigen::Map<Vec>(multipliers+offset,stages[k].ng)=up-lo;offset+=stages[k].ng;}
  d_ocp_qp_ipm_get_status(&ws,raw);d_ocp_qp_ipm_get_iter(&ws,iterations);return *raw==0?0:*raw==1?1:3;
 }catch(...){*raw=-998;return 3;}
}
#endif

#ifdef MISA_DAQP_MULTISTAGE
extern "C" {
#include <daqp/include/multistage.h>
}
// misa-wbc OcpProblem (column-major stages, x_0 fixed) through DAQP's
// multistage solver. The model persists in *handle between calls; vectors
// are overwritten in place (DAQP detects their changes), matrices are
// repacked only when they change.
struct DaqpMsState {
  int N=0,nx=0,nu=0; std::vector<int> ng;
  DAQPMultistage prob{}; DAQPWorkspace work{}; DAQPSettings settings{}; bool ready=false;
  std::vector<int> vnx,vnu,vnb,vng,idx0; std::vector<std::vector<double>> A,B,b,Q,S,R,q,r,C,D,lg,ug; std::vector<double> lb0,ub0;
  std::vector<double*> pA,pB,pb,pQ,pS,pR,pq,pr,pC,pD,plg,pug,plb,pub; std::vector<int*> pidx;
  ~DaqpMsState(){if(ready){work.settings=nullptr;free_daqp_multistage(&work);} daqp_multistage_pack_free(&prob);}
};
static void rowmajor(std::vector<double>& out,const double* colmajor,int rows,int cols){out.resize(size_t(rows)*cols);for(int i=0;i<rows;++i)for(int j=0;j<cols;++j)out[size_t(i)*cols+j]=colmajor[size_t(j)*rows+i];}
extern "C" int misa_native_ocp_daqp(int N,int nx,int nu,const double* initial,const MisaOcpStage* stages,int max_iter,double ftol,double otol,double* controls,double* multipliers,int* iterations,int* raw,uint64_t* times,uintptr_t* handle) noexcept {
 try {
  auto t=Clock::now();
  std::unique_ptr<DaqpMsState> local; DaqpMsState* st=handle?reinterpret_cast<DaqpMsState*>(*handle):nullptr;
  bool same=st&&st->N==N&&st->nx==nx&&st->nu==nu;
  if(same)for(int k=0;k<N;++k)same=same&&st->ng[k]==stages[k].ng;
  if(st&&!same){delete st;st=nullptr;*handle=0;}
  bool reused=st!=nullptr;times[4]=reused?1:0;
  if(!st){st=new DaqpMsState;if(handle)*handle=reinterpret_cast<uintptr_t>(st);else local.reset(st);
    st->N=N;st->nx=nx;st->nu=nu;st->ng.resize(N);for(int k=0;k<N;++k)st->ng[k]=stages[k].ng;
    for(auto* v:{&st->A,&st->B,&st->b,&st->S,&st->R,&st->r})v->resize(N);
    for(auto* v:{&st->Q,&st->q,&st->C,&st->D,&st->lg,&st->ug})v->resize(N+1);}
  // Fill the data (row-major matrices); note whether any matrix changed.
  bool mats=false;std::vector<double> tmp;
  auto setm=[&](std::vector<double>& dst,const double* src,int r_,int c_){rowmajor(tmp,src,r_,c_);if(tmp!=dst){dst=tmp;mats=true;}};
  auto setv=[&](std::vector<double>& dst,const double* src,int n_){dst.assign(src,src+n_);};
  for(int k=0;k<N;++k){auto &s=stages[k];int g=s.ng;
    setm(st->A[k],s.a,nx,nx);setm(st->B[k],s.b,nx,nu);setv(st->b[k],s.bias,nx);
    setm(st->Q[k],s.qmat,nx,nx);setm(st->R[k],s.rmat,nu,nu);setm(st->S[k],s.smat,nu,nx);setv(st->q[k],s.q,nx);setv(st->r[k],s.r,nu);
    setm(st->C[k],s.c,g,nx);setm(st->D[k],s.d,g,nu);
    st->lg[k].resize(g);st->ug[k].resize(g);
    for(int j=0;j<g;++j){st->lg[k][j]=std::isfinite(s.lower[j])?s.lower[j]:-DAQP_INF;st->ug[k][j]=std::isfinite(s.upper[j])?s.upper[j]:DAQP_INF;}}
  st->lb0.assign(initial,initial+nx);st->ub0.assign(initial,initial+nx);
  if(!reused){auto &p=st->prob;
    st->vnx.assign(N+1,nx);st->vnu.assign(N,nu);st->vnb.assign(N+1,0);st->vnb[0]=nx;st->vng.assign(N+1,0);for(int k=0;k<N;++k)st->vng[k]=stages[k].ng;
    st->idx0.resize(nx);for(int j=0;j<nx;++j)st->idx0[j]=nu+j;
    auto ptrs=[](std::vector<std::vector<double>>& v,std::vector<double*>& out,size_t len){out.assign(len,nullptr);for(size_t k=0;k<v.size()&&k<len;++k)out[k]=v[k].empty()?nullptr:v[k].data();};
    ptrs(st->A,st->pA,N);ptrs(st->B,st->pB,N);ptrs(st->b,st->pb,N);ptrs(st->S,st->pS,N);ptrs(st->R,st->pR,N);ptrs(st->r,st->pr,N);
    ptrs(st->Q,st->pQ,N+1);ptrs(st->q,st->pq,N+1);ptrs(st->C,st->pC,N+1);ptrs(st->D,st->pD,N+1);ptrs(st->lg,st->plg,N+1);ptrs(st->ug,st->pug,N+1);
    st->plb.assign(N+1,nullptr);st->pub.assign(N+1,nullptr);st->pidx.assign(N+1,nullptr);st->plb[0]=st->lb0.data();st->pub[0]=st->ub0.data();st->pidx[0]=st->idx0.data();
    p.N=N;p.nx=st->vnx.data();p.nu=st->vnu.data();p.nb=st->vnb.data();p.ng=st->vng.data();p.nc=nullptr;
    p.A=st->pA.data();p.B=st->pB.data();p.b=st->pb.data();p.Q=st->pQ.data();p.S=st->pS.data();p.R=st->pR.data();p.q=st->pq.data();p.r=st->pr.data();
    p.idxb=st->pidx.data();p.lb=st->plb.data();p.ub=st->pub.data();p.C=st->pC.data();p.D=st->pD.data();p.lg=st->plg.data();p.ug=st->pug.data();}
  daqp_default_settings(&st->settings);st->settings.primal_tol=ftol;st->settings.iter_limit=max_iter;
  int flag;
  if(!reused){
    if(daqp_multistage_pack(&st->prob)<0){*raw=-997;return 3;}
    st->work=DAQPWorkspace{};st->work.settings=&st->settings;
    flag=setup_daqp_multistage(&st->prob,&st->work);times[1]=ns(t);
    if(flag<0){*raw=flag;if(handle){delete st;*handle=0;}return flag==DAQP_EXIT_INFEASIBLE||flag==DAQP_EXIT_OVERDETERMINED_INITIAL?2:3;}
    st->ready=true;
  } else {
    int mask=DAQP_MULTISTAGE_UPDATE_SHIFT;
    if(mats){if(daqp_multistage_pack(&st->prob)<0){*raw=-997;return 3;}mask|=DAQP_MULTISTAGE_UPDATE_MATRICES;}
    flag=daqp_multistage_update(&st->work,mask);times[2]=ns(t);
    if(flag<0){*raw=flag;delete st;*handle=0;return 3;}
  }
  int nz=daqp_multistage_nz(&st->prob),m=daqp_multistage_m(&st->prob);
  std::vector<double> zbuf(nz),lam(m);DAQPResult res{};res.x=zbuf.data();res.lam=lam.data();
  t=Clock::now();daqp_multistage_solve(&res,&st->work);times[3]=ns(t);
  *raw=res.exitflag;*iterations=res.iter;
  for(int k=0;k<N;++k)std::copy(zbuf.begin()+size_t(k)*(nx+nu)+nx,zbuf.begin()+size_t(k)*(nx+nu)+nx+nu,controls+size_t(k)*nu);
  if(res.exitflag>0 && daqp_multistage_duals(&st->work,lam.data(),nullptr)){
    int off=0,src=nx;for(int k=0;k<N;++k){for(int j=0;j<stages[k].ng;++j)multipliers[off+j]=lam[src+j];off+=stages[k].ng;src+=stages[k].ng;}}
  int code=res.exitflag==DAQP_EXIT_OPTIMAL?0:res.exitflag==DAQP_EXIT_ITERLIMIT?1:res.exitflag==DAQP_EXIT_INFEASIBLE?2:3;
  if(code!=0&&handle){delete st;*handle=0;}
  return code;
 }catch(...){*raw=-998;return 3;}
}
extern "C" void misa_native_ocp_daqp_free(uintptr_t h) noexcept {delete reinterpret_cast<DaqpMsState*>(h);}
#endif
