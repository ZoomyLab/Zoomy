import sys; sys.argv=["x","none"]
exec(open("/tmp/claude-765404697/s/955125107850/scratchpad/opt.py").read().split("which=sys.argv")[0])
for name in ("d3k","d14k","d56k"):
    o=build(msh(os.environ["S"]+f"/msh/{name}.msh")); n=o["n"]; kk=2.5/.34**2; I=sps.identity(n)
    for k in ("A now: LSQ D,G,L","K2 exact, skew-corrected GG: L = -G*G"):
        D,G,L=options(o)[k]; DG=(D[0]@G[0]+D[1]@G[1]); lu=spl.splu((L-kk*I).tocsc())
        S=spl.LinearOperator((n,n),matvec=lambda v:v-(DG-kk*I)@lu.solve(v),dtype=float)
        ev=spl.eigs(S,k=4,which="LM",return_eigenvectors=False,maxiter=5000,tol=1e-6)
        print(name,n,k[:3],"rho(S)=%.3f"%abs(ev).max(),flush=True)
