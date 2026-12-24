"""Doblez sobre SC Ising: escala con la longitud de brazo y robustez (desorden, vertice perturbado, espin fuera del plano)."""
from doblez import *

# cadena recta periodica de facto: el gap se mide con el tercer nivel de la recta larga
if __name__=='__main__':
    # 1) parametros: se elige por el gap de la cadena RECTA, no por el resultado del doblez
    G=[dict(L=60,giro=0,mu_c=m,w=w,lam=l,mu_s=ms) for m in (-1.,0.,1.) for w in (.6,1.) for l in (.3,.6) for ms in (-1.,1.)]
    with ProcessPoolExecutor(4) as ex:
        R=sorted(((e[1]/.3,e[0]/.3,k) for (_,e,_),k in zip(ex.map(caso,[('',g) for g in G]),G) if e[0]/.3<.02),key=lambda r:-r[0])
        for r in R[:4]: print('recta gap %.3f E0 %.4f'%r[:2],r[2])
        b={k:v for k,v in R[0][2].items() if k not in('L','giro')}
        # 2) escala con L; 3) perturbaciones
        J=[('%s L=%d'%(n,L),dict(b,L=L,giro=g)) for n,g in (('recta',0),('60',1),('120',2)) for L in (40,80,140)]
        J+=[('60 desorden %.1f s%d'%(d,s),dict(b,L=100,giro=1,dis=d,semilla=s)) for d in (.1,.3) for s in range(3)]
        J+=[('120 desorden 0.3 s%d'%s,dict(b,L=100,giro=2,dis=.3,semilla=s)) for s in range(2)]
        for nom,e,c in ex.map(caso,J): print('%-22s |E|/Delta:'%nom,(e[:5]/.3).round(5),'vertice:',c[::1].round(2),flush=True)
