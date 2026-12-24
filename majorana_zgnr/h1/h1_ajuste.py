"""H1: ajuste continuo (t11,t12,t22,e0 libres; rotacion C3 correcta; lambda=0.2; mu solo en la cinta) a los 4 cierres y a los puntos de Fermi de Ma v3.
Luego compara la curva Eg(mu) de la Fig. 2d, que NO entra en el ajuste."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import differential_evolution
from zgnr_bdg import *
BL=np.array([-.360,-.047,.186,.498]); MF={f:scf(dict(P,F=f)) for f in (.12,-.12)}; n=12; R=np.arange(24)<12
KS=np.linspace(0,1,41)*np.pi
# parte normal con hoppings libres
def mats(x,w,F,lam=.2): return blocks(dict(P,t11=x[0],t12=x[1],t22=x[2],eps2=x[3],mu_s=0,lam=lam,w=w,F=F),MF[F],0)[:2]
# Hamiltoniano normal en k
def Hk(h,T,k): k=np.atleast_1d(k)[:,None,None]; return h+T*np.exp(1j*k)+T.conj().T*np.exp(-1j*k)
# desajuste con los cierres y los puntos de Fermi publicados
def costo(x,w,F,lam):
    h,T=mats(x,w,F,lam); I=np.diag(R*1.)
    G=Hk(h,T,[0,np.pi]); c=0
    for m in BL: c+=min(abs(np.linalg.eigvalsh(G-m*I)).min()/.004,5)**2
    E=np.linalg.eigvalsh(Hk(h,T,np.array([.410,.478,.831])*np.pi)+.23*I); c+=(np.minimum(abs(E).min(1)/.006,5)**2).sum()
    # numero de cruces en 0<k<pi a mu=-0.23 (deben ser 3) y paridad en cada tramo
    N=(np.linalg.eigvalsh(Hk(h,T,KS)+.23*I)<0).sum(1); c+=4*max(0,abs(np.diff(N)).sum()-3)
    s=[np.prod(np.linalg.slogdet(G-m*I)[0].real) for m in (-.42,-.2,.07,.35)]; c+=5*sum(a!=b for a,b in zip(s,(1,-1,1,-1)))
    return c
# recorre las combinaciones de un trabajo
def corre(a):
    w,F,lam,sd=a; r=differential_evolution(costo,[(-.6,.6),(0,.6),(-.6,.6),(-2.5,2.5)],args=(w,F,lam),seed=sd,popsize=14,maxiter=110,tol=1e-6,polish=False); return r.fun,a,r.x
# cálculo e impresión de resultados
if __name__=='__main__':
    J=[(w,F,.2,s) for w in (.1,.1*2**.5) for F in (-.12,.12) for s in range(6 if F<0 else 2)]
    with ProcessPoolExecutor(4) as ex:
        S=sorted(ex.map(corre,J),key=lambda r:r[0])
    for f,a,x in S: print('costo %.2f'%f,'w=%.3f F=%+.2f lam=%g s%d'%a,'t11,t12,t22,e0 =',x.round(3).tolist(),flush=True)
