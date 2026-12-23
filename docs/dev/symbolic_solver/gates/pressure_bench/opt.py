# projection options on Delaunay meshes: stability rho(I - DG L^-1) (screened, k) and accuracy of the projection
exec(open("/tmp/claude-765404697/s/955125107850/scratchpad/mgtest.py").read().split('if __name__')[0])
import scipy.sparse as sps, scipy.linalg as sla, scipy.sparse.linalg as spl
from zoomy_core.mesh.base_mesh import BaseMesh
def msh(f): return up(BaseMesh.from_msh(f))
def build(m):
    n=int(m.n_inner_cells); nbr=np.asarray(m.lsq_neighbors)[:n]; bdy=np.asarray(m.lsq_boundary_face_neighbors)[:n]; A=np.asarray(m.lsq_gradQ)[:n]
    mi=[tuple(map(int,x)) for x in m.lsq_monomial_multi_index]; sf=np.asarray(m.lsq_scale_factors)
    fc=np.asarray(m.face_cells); bfi=np.asarray(m.boundary_face_face_indices)[:int(m.n_boundary_faces)]; owner=fc[0][bfi]
    names=list(m.boundary_conditions_sorted_names); tag=np.array([names[i] for i in np.asarray(m.boundary_face_function_numbers,int)[:len(bfi)]])
    w_=nbr.shape[1]
    def lsq(idx,sg):
        w=A[...,mi.index(idx)]*sf[mi.index(idx)]; r=np.repeat(np.arange(n),w_)
        M=sps.csr_matrix((w[:,:w_].ravel(),(r,nbr.ravel())),shape=(n,n)); d=-w[:,:w_].sum(1)
        on=bdy>=0; wb=np.where(on,w[:,w_:],0); f=np.maximum(bdy,0)
        M=M+sps.csr_matrix((wb[on]*sg[f[on]],(np.nonzero(on)[0],owner[f[on]])),shape=(n,n)); d-=wb.sum(1)
        return (M+sps.diags(d)).tocsr()
    R=(tag=="right"); sP=np.where(R,-1.,1.); sx=np.where(tag=="left",-1.,1.); sy=np.where((tag=="top")|(tag=="bottom"),-1.,1.)
    Gl=[lsq((1,0),sP),lsq((0,1),sP)]; Dl=[lsq((1,0),sx),lsq((0,1),sy)]; Ll=lsq((2,0),sP)+lsq((0,2),sP)
    # face-based (Green-Gauss mean, adjoint, two-point)
    x=np.asarray(m.cell_centers)[:2,:n]; V=np.asarray(m.cell_volumes)[:n]; N=np.asarray(m.face_normals)[:2]; a=np.asarray(m.face_volumes)
    fx=np.asarray(m.face_centers); fx=fx[:,:2].T if fx.shape[0]==fc.shape[1] else fx[:2]
    isb=np.zeros(fc.shape[1],bool); isb[bfi]=True; f=np.flatnonzero(~isb&(fc[1]<n)); i,j=fc[0][f],fc[1][f]
    d=x[:,j]-x[:,i]; s=np.sign((d*N[:,f]).sum(0)); nb=N[:,f]*a[f]*s
    def M_(vals,rows,cols): return sps.csr_matrix((vals,(rows,cols)),shape=(n,n))
    G=[];D=[]
    ob=owner; nbb=N[:,bfi]*a[bfi]*np.sign(((fx[:,bfi]-x[:,ob])*N[:,bfi]).sum(0))
    for k in range(2):
        h=.5*nb[k]; core=M_(np.r_[h,h,-h,-h],np.r_[i,i,j,j],np.r_[i,j,j,i])
        G.append(sps.diags(1/V)@(core+M_(nbb[k]*(~R),ob,ob))); D.append(sps.diags(1/V)@(core+M_(nbb[k]*R,ob,ob)))
    nh=N/np.linalg.norm(N,axis=0); wt=a[f]/np.abs((d*nh[:,f]).sum(0)); db=np.abs(((fx[:,bfi]-x[:,ob])*nh[:,bfi]).sum(0))
    Lt=sps.diags(1/V)@(M_(np.r_[-wt,wt,-wt,wt],np.r_[i,i,j,j],np.r_[i,j,j,i])+M_(-(a[bfi]/db)*R,ob,ob))
    # inner cells (stencil off the boundary) for the interior error
    inner=~(bdy>=0).any(1)
    return dict(n=n,x=x,V=V,inner=inner,Gl=Gl,Dl=Dl,Ll=Ll.tocsr(),Gg=G,Dg=D,Lt=Lt.tocsr())
def options(o):
    DGl=o["Dl"][0]@o["Gl"][0]+o["Dl"][1]@o["Gl"][1]; DGg=o["Dg"][0]@o["Gg"][0]+o["Dg"][1]@o["Gg"][1]
    DgGl=o["Dg"][0]@o["Gl"][0]+o["Dg"][1]@o["Gl"][1]
    return {"A now: LSQ D,G,L":(o["Dl"],o["Gl"],o["Ll"]),
            "B compatible: GG D, adjoint G, two-point L":(o["Dg"],o["Gg"],o["Lt"]),
            "C Rhie-Chow-like: GG D, LSQ G, two-point L":(o["Dg"],o["Gl"],o["Lt"]),
            "D exact LSQ: L = D G":(o["Dl"],o["Gl"],DGl),
            "E stabilized exact: L = DG + (two-point - DGgg)":(o["Dl"],o["Gl"],DGl+o["Lt"]-DGg),
            "F exact compatible: L = DGgg":(o["Dg"],o["Gg"],DGg)}
pi=np.pi
def field(x):
    X,Y=x; c=lambda t:np.cos(t); s_=lambda t:np.sin(t)
    ax,ay=pi/3,pi/.3
    psi_y=s_(ax*(X+1.5))*ay*c(ay*Y); psi_x=ax*c(ax*(X+1.5))*s_(ay*Y)
    bx,by=pi/6,pi/.3
    phi=c(bx*(X+1.5))*c(by*Y); phx=-bx*s_(bx*(X+1.5))*c(by*Y); phy=-by*c(bx*(X+1.5))*s_(by*Y)
    return np.array([psi_y,-psi_x]),np.array([phx,phy]),phi
import sys
which=sys.argv[1]
if which=="acc":
  prev={}
  for name in ("d700","d3k","d14k","d56k"):
    m=msh(os.environ["S"]+f"/msh/{name}.msh"); o=build(m); x=o["x"]; sol,grad,phi=field(x); us=sol+grad
    h=np.sqrt(o["V"].mean())
    for k,(D,G,L) in options(o).items():
        try:
            P=spl.spsolve(L.tocsc(),D[0]@us[0]+D[1]@us[1]); u=us-np.array([G[0]@P,G[1]@P])
            e=np.sqrt((o["V"]*((u-sol)**2).sum(0)).sum()/o["V"].sum()); ei=np.sqrt((o["V"]*((u-sol)**2).sum(0))[o["inner"]].sum()/o["V"][o["inner"]].sum())
            div=D[0]@u[0]+D[1]@u[1]
            r=f" order {np.log(prev[k][0]/e)/np.log(prev[k][1]/h):5.2f}/{np.log(prev[k][2]/ei)/np.log(prev[k][1]/h):5.2f}" if k in prev else ""
            prev[k]=(e,h,ei); print(f"{name:5s} n={o['n']:6d} {k:48s} |u-u_exact| {e:.2e} interior {ei:.2e}{r}",flush=True)
        except Exception as ex: print(name,k,"FAILED",repr(ex)[:80])
else:
  for name in ("d700","d3k"):
    m=msh(os.environ["S"]+f"/msh/{name}.msh"); o=build(m); I=np.eye(o["n"])
    for kk in (0.,2.5/.34**2):
        for k,(D,G,L) in options(o).items():
            DG=(D[0]@G[0]+D[1]@G[1]).toarray(); Ld=L.toarray()
            lam=sla.eigvals(np.linalg.solve(Ld-kk*I,DG-kk*I)); g=abs(1-lam)
            cond=np.linalg.cond(Ld-kk*I) if o["n"]<1000 else float("nan")
            print(f"{name:5s} k={kk:5.1f} {k:48s} rho={g.max():8.3f} modes>1: {(g>1+1e-9).sum():4d}  Re(eig L)>0: {(sla.eigvals(Ld).real>1e-9).sum():3d} cond {cond:.1e}",flush=True)
