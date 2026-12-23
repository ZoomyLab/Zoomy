"""bench.py BACKEND SOLVER NX N_STEPS OUT [case]: VAM(1) Chorin L2P channel (or dry bump)."""
import sys, os, time, re, json
from pathlib import Path
import numpy as np
G=Path(os.environ["WT"])/"docs/dev/symbolic_solver"
sys.path[:0]=[str(G/"gates"),str(G/"matrix")]
sys.argv, args = [sys.argv[0]], sys.argv[1:]
backend, solver, nx, n, out = args[0], args[1], int(args[2]), int(args[3]), Path(args[4])
case = args[5] if len(args)>5 else "wave"; ranks=int(os.environ.get("RANKS","1"))
import common
from zoomy_core.symsolver.settings import LinearSolver
import large
from cases import wave_q0
dt = 1e-4*3200/nx*float(os.environ.get("DTF","1"))
def dry_q0(names, xc):
    q=np.zeros((len(names),xc.shape[1])); b=0.2*np.exp(-xc[0]**2/(2*.2**2))
    q[names.index("b")]=b; q[names.index("h")]=np.maximum(np.where(xc[0]<0.5,0.34-b,0.015),0.015); return q
q0 = wave_q0 if case=="wave" else dry_q0
MESH=os.environ.get("MESH","box")
def tri(nx,ny,nsm):
    from zoomy_core.mesh import ensure_lsq_mesh
    from zoomy_core.mesh.base_mesh import BaseMesh
    xs,ys=np.linspace(-1.5,1.5,nx+1),np.linspace(0,.3,ny+1); vid=lambda i,k:i*(ny+1)+k
    X=np.array(np.meshgrid(xs,ys,indexing="ij")).reshape(2,-1)
    I,K=np.meshgrid(np.arange(nx+1),np.arange(ny+1),indexing="ij"); inn=((I>0)&(I<nx)&(K>0)&(K<ny)).ravel()
    X=X+float(os.environ.get("JIT","0.2"))*3./nx*np.random.default_rng(0).uniform(-1,1,X.shape)*inn
    if os.environ.get("MAP"):
        xx,yy=X.copy(); X=np.array([xx+0.08*np.sin(2*np.pi*xx/1.5)*np.cos(np.pi*yy/.3), yy+0.02*np.sin(2*np.pi*yy/.3)*np.cos(2*np.pi*xx/3)])
    i,k=[a.ravel() for a in np.meshgrid(np.arange(nx),np.arange(ny),indexing="ij")]
    a,b,c,d=vid(i,k),vid(i+1,k),vid(i+1,k+1),vid(i,k+1); o=(i+k)%2==1
    tris=np.concatenate([np.where(o,[a,b,c],[a,b,d]),np.where(o,[a,c,d],[b,c,d])],axis=1)
    tags={}
    for k in range(ny): tags[(vid(0,k),vid(0,k+1))]=0; tags[(vid(nx,k),vid(nx,k+1))]=1
    for i in range(nx): tags[(vid(i,0),vid(i+1,0))]=2; tags[(vid(i,ny),vid(i+1,ny))]=3
    return ensure_lsq_mesh(BaseMesh.from_arrays(X,tris,"triangle",face_tags=tags,tag_names={0:"left",1:"right",2:"bottom",3:"top"}),nsm)
S=LinearSolver(solver); mesh,systems=large.vam_large(nx if MESH=="box" else 20)
if MESH.endswith(".msh"):
    from zoomy_core.mesh import ensure_lsq_mesh
    from zoomy_core.mesh.base_mesh import BaseMesh
    mesh=ensure_lsq_mesh(BaseMesh.from_msh(MESH),systems[0]); nx=int(np.sqrt(mesh.n_inner_cells/0.2)); dt=1e-4*3200/nx*float(os.environ.get("DTF","1"))
if MESH=="tri": mesh=tri(nx,nx//10,systems[0])
if os.environ.get("GENERAL"):
    import zoomy_jax.symsolver.screened as _sc
    def _no(*a): raise NotImplementedError
    _sc.grid_of=_no
kw=dict(dt=dt,cfl_check_every=0,mood=False)
if backend=="jax":
    import jax, jax.numpy as jnp
    from zoomy_jax.symsolver.solver import SymbolicChorinSolverJax
    from mpi4py import MPI
    comm=MPI.COMM_WORLD if ranks>1 else None
    kw.pop("mood"); kw["comm"]=comm; bar=comm.Barrier if comm else (lambda:None)
    s=SymbolicChorinSolverJax(time_end=dt,pressure_linear_solver=S,**kw)
    Q,A=s.setup(mesh,*systems); nc=Q.shape[1]
    Q=jnp.asarray(q0([str(v) for v in s.nsm.state],np.asarray(s.mesh_np.cell_centers)[:,:nc])); A=s.initial_aux(Q,A)
    t0=time.perf_counter(); s.run(Q,A)[1].block_until_ready(); t1=time.perf_counter()
    s.time_end=n*dt*(1-1e-9) ; r=s.run(Q,A); r[1].block_until_ready(); bar(); t2=time.perf_counter(); r=s.run(Q,A); r[1].block_until_ready(); bar(); t3=time.perf_counter()
    Qe=np.asarray(r[1])
    if comm:
        Qe=s.partition.gather(Qe)
        if comm.Get_rank(): sys.exit(0)
    ms=1e3*(t3-t2)/n; extra=dict(compile=t1-t0,dev=str(jax.devices()[0]))
    cc=np.asarray(s.mesh_np.cell_centers)[:2,:nc]
else:
    import cases
    from zoomy_amrex.symsolver import SymbolicChorinSolverAmrex
    r=cases.Run("b",lambda:(mesh,systems),n*dt,dt=dt,chorin=True,q0=q0); m,sy,Q0,_=cases.prepare(r)
    s=SymbolicChorinSolverAmrex(ranks=ranks,gpu=True,linear_solver=S,time_end=n*dt*(1-1e-9),**kw)
    t,Qe=s.run(m,sy,Q0,out.with_suffix(".work")); ms=1e3*s.wall/n
    g=re.search(r"linsolve summary.*",s.log); extra=dict(line=g.group(0) if g else s.log[-600:]); cc=np.asarray(m.cell_centers)[:2,:Q0.shape[1]]
np.savez(out,Q=Qe)
print("RESULT",backend,solver,f"nx={nx} cells={Qe.shape[1]} case={case} ranks={ranks} ms/step={ms:.1f}",extra,"finite",np.isfinite(Qe).all(),flush=True)
