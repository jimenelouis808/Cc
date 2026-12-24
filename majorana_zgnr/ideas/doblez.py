"""Prueba de concepto: cadena semimetálica (un solo espín, en el plano) doblada sobre un superconductor Ising triangular.
El espín-órbita Ising cambia de signo entre direcciones a 60 grados: el doblez de 60 deberia ser una union pi y el de 120 no.
Modelo minimo, parametros exagerados (Delta grande) para que quepa en una red pequena. NO es un material real."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from concurrent.futures import ProcessPoolExecutor

# direcciones de primeros vecinos de la red triangular, en coordenadas (a1,a2)
D=[(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]

# sitios de la cadena: brazo de L sitios, vertice y otro brazo girado `giro` pasos de 60 grados
def cadena(L,giro):
    p=[(-i,0) for i in range(L,0,-1)]+[(0,0)]; d=D[giro%6]; return p+[(d[0]*i,d[1]*i) for i in range(1,L+1)]

# Hamiltoniano BdG: SC con hopping t, Ising lam, pairing singlete Dl; cadena de un espin en la direccion phi del plano
def H(L,giro,t=1.,mu_s=-1.,lam=.3,Dl=.3,tc=1.,mu_c=-1.,w=.6,phi=0.,margen=7,dis=0.,semilla=0):
    ch=cadena(L,giro); S={}
    for a,b in ch:                                  # parche de SC alrededor de la cadena
        for i in range(-margen,margen+1):
            for j in range(-margen,margen+1):
                if abs(i+j)<=margen: S.setdefault((a+i,b+j),len(S))
    n=len(S); N=2*n+len(ch); h=sp.lil_matrix((N,N),dtype=complex); d=sp.lil_matrix((N,N),dtype=complex)
    for (a,b),i in S.items():
        h[2*i,2*i]=h[2*i+1,2*i+1]=-mu_s; d[2*i,2*i+1]=Dl; d[2*i+1,2*i]=-Dl
        for q in range(6):
            j=S.get((a+D[q][0],b+D[q][1]))
            if j is not None:
                for s in (0,1): h[2*i+s,2*j+s]=-t+1j*lam*(1-2*s)*(-1)**q    # signo alterno cada 60 grados
    rng=np.random.default_rng(semilla); f=np.array([1,np.exp(1j*phi)])/2**.5
    for k,c in enumerate(ch):
        i=S[c]; K=2*n+k; h[K,K]=-mu_c+dis*rng.uniform(-1,1)
        if k: h[K,K-1]=h[K-1,K]=-tc
        for s in (0,1): h[2*i+s,K]=w*f[s]; h[K,2*i+s]=w*np.conj(f[s])
    h=h.tocsr(); d=d.tocsr(); return sp.bmat([[h,d],[d.conj().T,-h.conj()]]).tocsc(),N,n,len(ch)

# niveles mas bajos y donde viven (extremos / vertice de la cadena)
def caso(a):
    nom,kw=a; M,N,n,m=H(**kw); assert abs(M-M.conj().T).max()<1e-12
    e,v=sla.eigsh(M,k=10,sigma=1e-7); o=np.argsort(abs(e)); e=e[o]; v=v[:,o]; r=abs(v[:N])**2+abs(v[N:])**2; c=r[2*n:]; c=c/c.sum(0); q=m//6
    cen=c[m//2-q:m//2+q+1].sum(0); return nom,np.sort(abs(e))[::2],cen[:6]

if __name__=='__main__':
    L=30; J=[('recta',dict(L=L,giro=0)),('doblez 60',dict(L=L,giro=1)),('doblez 120',dict(L=L,giro=2)),('60 sin Ising',dict(L=L,giro=1,lam=0.)),('60, L=40',dict(L=40,giro=1)),('120, L=40',dict(L=40,giro=2)),('60, desorden 0.2',dict(L=L,giro=1,dis=.2)),('60, phi=90',dict(L=L,giro=1,phi=np.pi/2))]
    with ProcessPoolExecutor(4) as ex:
        for nom,e,c in ex.map(caso,J): print('%-18s |E|/Delta:'%nom,(e/.3).round(4),'peso en el vertice:',c.round(2),flush=True)
