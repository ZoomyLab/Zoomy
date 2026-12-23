import gmsh,sys,time
lc=float(sys.argv[1]); out=sys.argv[2]; t=time.time()
gmsh.initialize(); gmsh.option.setNumber("General.Verbosity",1); gmsh.option.setNumber("Mesh.MshFileVersion",2.2); gmsh.option.setNumber("Mesh.Binary",1); gmsh.option.setNumber("Mesh.Algorithm",int(sys.argv[3]) if len(sys.argv)>3 else 5)
gmsh.option.setNumber("Mesh.MeshSizeMax",lc); gmsh.option.setNumber("Mesh.MeshSizeMin",lc)
g=gmsh.model.geo; p=[g.addPoint(x,y,0,lc) for x,y in((-1.5,0),(1.5,0),(1.5,.3),(-1.5,.3))]; l=[g.addLine(p[i],p[(i+1)%4]) for i in range(4)]
s=g.addPlaneSurface([g.addCurveLoop(l)]); g.synchronize()
for n,c in zip(("bottom","right","top","left"),l): gmsh.model.setPhysicalName(1,gmsh.model.addPhysicalGroup(1,[c]),n)
gmsh.model.setPhysicalName(2,gmsh.model.addPhysicalGroup(2,[s]),"domain"); gmsh.model.mesh.generate(2); gmsh.write(out)
n=sum(len(e) for e in gmsh.model.mesh.getElements(2)[1]); import numpy as np
q=np.array(gmsh.model.mesh.getElementQualities(np.concatenate(gmsh.model.mesh.getElements(2)[1]).tolist(),"minSICN")); print(out,"cells",n,"quality min/mean %.2f %.2f"%(q.min(),q.mean()),"s %.0f"%(time.time()-t))
