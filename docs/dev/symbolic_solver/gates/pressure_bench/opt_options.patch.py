f="/tmp/claude-765404697/s/955125107850/scratchpad/opt.py"; t=open(f).read()
t=t.replace('''    return dict(n=n,x=x,V=V,''','''    # skew-corrected Green-Gauss: the face value at the face centre from the LSQ gradients
    Pi=sps.csr_matrix((np.ones(len(f)),(np.arange(len(f)),i)),shape=(len(f),n)); Pj=sps.csr_matrix((np.ones(len(f)),(np.arange(len(f)),j)),shape=(len(f),n))
    r=fx[:,f]-.5*(x[:,i]+x[:,j]); W=sum(sps.diags(.5*r[e])@(Pi+Pj)@Gl[e] for e in range(2))
    Pb=sps.csr_matrix((np.ones(len(bfi)),(np.arange(len(bfi)),ob)),shape=(len(bfi),n)); rb=fx[:,bfi]-x[:,ob]
    Wb=sum(sps.diags(rb[e]*(~R))@Pb@Gl[e] for e in range(2))
    Gk=[G[k]+sps.diags(1/V)@((Pi-Pj).T@sps.diags(nb[k])@W+Pb.T@sps.diags(nbb[k])@Wb) for k in range(2)]
    return dict(Gk=[g.tocsr() for g in Gk],n=n,x=x,V=V,''')
t=t.replace('''    return {"A now''','''    adj=lambda G:[(-sps.diags(1/o["V"])@G[k].T@sps.diags(o["V"])).tocsr() for k in range(2)]
    Da,Dk=adj(o["Gl"]),adj(o["Gk"])
    LGl=-(Da[0]@o["Gl"][0]+Da[1]@o["Gl"][1]) if False else (Da[0]@o["Gl"][0]+Da[1]@o["Gl"][1])
    return {"G1 adjoint LSQ: D=-G*, LSQ G, LSQ L":(Da,o["Gl"],o["Ll"]),
            "G2 exact adjoint LSQ: L = -G*G":(Da,o["Gl"],LGl),
            "K2 exact, skew-corrected GG: L = -G*G":(Dk,o["Gk"],Dk[0]@o["Gk"][0]+Dk[1]@o["Gk"][1]),
            "K1 skew-corr. GG, D=-G*, two-point L":(Dk,o["Gk"],o["Lt"]),
            "A now''')
open(f,"w").write(t)
