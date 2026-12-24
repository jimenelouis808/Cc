"""H1: estructura del SC contra Liu 2013 (formulas NN) y contra pybinding, y sensibilidad del gap a mu=-0.25."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from zgnr_bdg import *
# H(k) del SC 2D con los hoppings del código
def bulk(p,kx,ky):
    # H(k) del SC 2D con los hoppings del codigo, H=sum E(R) e^{ikR}, a=1
    return sum(M*np.exp(1j*(kx*np.cos(np.radians(a))+ky*np.sin(np.radians(a)))) for a,M in tmd_hops(p).items())
# fórmulas cerradas del modelo NN de Liu
def liu(p,kx,ky):
    # bloque dxy,dx2-y2 del modelo NN (sin eps2)
    a,b=kx/2,np.sqrt(3)*ky/2; t11,t12,t22=p['t11'],p['t12'],p['t22']
    h11=(t11+3*t22)*np.cos(a)*np.cos(b)+2*t11*np.cos(2*a); h22=(3*t11+t22)*np.cos(a)*np.cos(b)+2*t22*np.cos(2*a)
    h12=np.sqrt(3)*(t22-t11)*np.sin(a)*np.sin(b)+4j*t12*np.sin(a)*(np.cos(a)-np.cos(b))
    return np.array([[h11,h12],[np.conj(h12),h22]])
# matrices de pybinding, como control independiente
def pyb(p,kx,ky):
    # h1,h2,h3 de pybinding (celdas [1,0],[0,-1],[1,-1]); prueba ambas convenciones de fase
    t11,t12,t22=p['t11'],p['t12'],p['t22']; r=np.sqrt(3)
    h1=np.array([[t11,-t12],[t12,t22]]); h2=np.array([[t11/4+.75*t22,r/4*(t11-t22)-t12],[r/4*(t11-t22)+t12,.75*t11+t22/4]])
    h3=np.array([[t11/4+.75*t22,r/4*(t22-t11)+t12],[r/4*(t22-t11)-t12,.75*t11+t22/4]])
    out=[]
    for s in (1,-1):
        H=sum(h*np.exp(1j*s*(kx*x+ky*y)) for h,x,y in ((h1,1,0),(h2,-.5,-r/2),(h3,.5,-r/2))); out.append(H+H.conj().T)
    return out
# un caso de sensibilidad: devuelve nu y gap
def caso(a):
    nom,kw,mu,fl=a; q=dict(P); q.update(kw); mf=scf(q); h,T,D=blocks(q,mf,mu); n=4*q['W']
    if fl=='soc-': h=h.copy(); L=np.kron(np.kron(np.eye(q['W']),np.array([[0,1j],[-1j,0]])),sz)*q['lam']; h[n:,n:]-=2*L
    if fl=='t12T': q2=dict(q,t12=-q['t12']); h,T,D=blocks(q2,mf,mu)
    if fl=='A': # tunel a la subred A en vez de B
        h=h.copy(); V=np.zeros((2*q['W'],2*q['W']))
        for j in range(q['W']): V[2*j,2*j:2*j+2]=q['w']
        V=np.kron(V,s0); h[:n,n:]=V; h[n:,:n]=V.T
    return nom,z2(h,T,D),gap(h,T,D)/q['Delta']
# cálculo e impresión de resultados
if __name__=='__main__':
    rng=np.random.default_rng(0); K=rng.uniform(-7,7,(200,2))
    print('codigo vs Liu:',max(abs(bulk(P,*k)-liu(P,*k)).max() for k in K))
    print('codigo vs pybinding (+,-):',[max(abs(bulk(P,*k)-pyb(P,*k)[i]).max() for k in K) for i in (0,1)])
    c=[('base',{},-.25,'')]
    c+=[('eps2=%g'%e,dict(eps2=e),-.25,'') for e in (-.1,-.05,.05,.1,2.104)]
    c+=[('mu=%g'%m,{},m,'') for m in (-.2,-.22,-.24,-.26,-.28,-.3,.25)]
    c+=[('w=%g'%w,dict(w=w),-.25,'') for w in (.09,.11,.115,.12)]
    c+=[('lam=%g'%l,dict(lam=l),-.25,'') for l in (.1,.15,.25,.4)]
    c+=[('F=%g'%f,dict(F=f),-.25,'') for f in (-.12,.1,.11,.13,.14)]
    c+=[('U=%g'%u,dict(U=u),-.25,'') for u in (2.7,3.0)]
    c+=[('Delta=%g'%d,dict(Delta=d),-.25,'') for d in (.0005,.002,.01,.04)]
    c+=[('t=%g'%t,dict(t=t,U=t),-.25,'') for t in (2.7,3.0)]
    c+=[('LDA/otro TMD WS2',dict(t11=.286,t12=.384,t22=-.061),-.25,''),('MoSe2',dict(t11=.211,t12=.290,t22=.130),-.25,''),('WSe2',dict(t11=.263,t12=.329,t22=.034),-.25,'')]
    c+=[('SOC signo opuesto',{},-.25,'soc-'),('t12 signo opuesto',{},-.25,'t12T'),('tunel a subred A',{},-.25,'A')]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(caso,c): print('%-22s nu=%+d gap/Delta=%.4f'%r,flush=True)
