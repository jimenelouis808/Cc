"""H1: busca que convencion discreta reproduce Eg/Delta=0.149058 (Delta=0.1 meV) y 0.148805 (5 meV) de Ma v3, Fig. S4."""
import itertools, numpy as np
from concurrent.futures import ProcessPoolExecutor
from zgnr_bdg import *
MF={f:scf(dict(P,F=f)) for f in (.12,-.12)}
# arma el BdG de una combinación discreta
def arma(c,mu=-.25,Dl=1e-3,wb=.1):
    # c: factor de w, signo relativo entre orbitales, eps2, factor de lambda, F, signo de t12, orden de orbitales, factor de Delta
    fw,so,eps2,fl,F,st,orden,fd=c
    q=dict(P,w=wb*fw,eps2=eps2,lam=.2*fl,F=F,Delta=Dl*fd,t12=st*P['t12'])
    if orden: q['t11'],q['t22']=q['t22'],q['t11']
    h,T,D=blocks(q,MF[F],mu); n=4*q['W']
    # signo relativo del tunel en el segundo orbital
    s=np.ones(len(h)); s[n:]=np.tile([1,1,so,so],q['W']); m=np.ones_like(h); m[:n,n:]=s[n:]; m[n:,:n]=s[n:,None]
    return h*m,T,D
# evalúa una combinación
def f(c): b=arma(c); return c,z2(*b),gap(*b,nk=601,refine=3)/1e-3
# cálculo e impresión de resultados
if __name__=='__main__':
    C=list(itertools.product((1,2**.5,2**-.5),(1,-1),(0.,2.104),(1,.5),(.12,-.12),(1,-1),(0,1),(1,2)))
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(f,C,chunksize=8))
    R.sort(key=lambda r:abs(r[2]-.14905)); print(len(R),'casos; (w, signo orb, eps2, lam, F, signo t12, orden, Delta)')
    for c,z,g in R[:14]: print([round(float(x),3) for x in c],'nu=%+d %.5f'%(z,g), '| huella: %.6f %.6f'%tuple(gap(*arma(c,Dl=d),nk=601,refine=4)/d for d in (1e-4,5e-3)))
