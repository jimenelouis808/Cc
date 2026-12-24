"""ZGNR semimetalica + superconductor Ising (2 orbitales) : BdG tight-binding.
Modelo: Ma, Pizzochero, Chaudhary, arXiv:2506.14999. Energias en eV, longitudes en A.
Implementacion independiente; ver supuestos en CLAUDE.md
"""
import numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
s0=np.eye(2); sx=np.array([[0,1],[1,0.]]); sz=np.diag([1.,-1]); isy=np.array([[0,1],[-1,0.]])
A_CC=1.42
P=dict(W=3,t=2.88,U=2.88,F=0.12,lam=0.2,mu_s=1.0,eps2=0.0,Delta=1e-3,w=0.1,
       t11=0.218,t12=0.338,t22=0.057)   # t11,t12,t22: Liu et al. 2013, MoS2-GGA (supuesto)

def ribbon(W,t):
    """H(k)=H0+T e^{ik}+h.c.; sitios A_j=2j, B_j=2j+1"""
    n=2*W; H0=np.zeros((n,n)); T=np.zeros((n,n)); y=np.zeros(n)
    for j in range(W):
        a,b=2*j,2*j+1; y[a]=1.5*A_CC*j; y[b]=y[a]+.5*A_CC
        H0[a,b]=H0[b,a]=-t
        # filas alternadas: B_j a la derecha (par) o a la izquierda (impar) de A_j
        if j%2==0: T[a,b]=0; T[b,a]=-t      # B(n) - A(n+1)
        else:      T[a,b]=-t                # A(n) - B(n+1)
        if j<W-1: H0[b,b+1]=H0[b+1,b]=-t
    return H0,T,y-y.mean()

def scf(p,nk=400,it=4000,tol=1e-11,mix=.3):
    """campo medio de Hubbard colineal, semilleno, orden AF entre bordes"""
    H0,T,y=ribbon(p['W'],p['t']); n=len(y); eps=p['F']*y
    ks=2*np.pi*(np.arange(nk)+.5)/nk
    Hk=H0[None]+np.exp(1j*ks)[:,None,None]*T+np.exp(-1j*ks)[:,None,None]*T.T+np.diag(eps)
    s=np.where(np.arange(n)%2==0,.2,-.2); nu,nd=.5+s,.5-s
    for i in range(it):
        eu,vu=np.linalg.eigh(Hk+np.diag(p['U']*(nd-.5))); ed,vd=np.linalg.eigh(Hk+np.diag(p['U']*(nu-.5)))
        ef=np.sort(np.r_[eu.ravel(),ed.ravel()])[n*nk-1:n*nk+1].mean()
        a=((abs(vu)**2)*(eu<ef)[:,None,:]).sum((0,2))/nk; b=((abs(vd)**2)*(ed<ef)[:,None,:]).sum((0,2))/nk
        err=max(abs(a-nu).max(),abs(b-nd).max()); nu=(1-mix)*nu+mix*a; nd=(1-mix)*nd+mix*b
        if err<tol: break
    return dict(nu=nu,nd=nd,ef=ef,ks=ks,eu=eu,ed=ed,err=err)

def tmd_hops(p):
    E=np.array([[p['t11'],p['t12']],[-p['t12'],p['t22']]]); c,s=-.5,np.sqrt(3)/2
    D=np.array([[c,s],[-s,c]]); out={0:E}
    # R(theta) con theta=0,120,240 y opuestos (transpuestas)
    out[120]=D.T@E@D; out[240]=D@E@D.T
    out[180]=out[0].T; out[300]=out[120].T; out[60]=out[240].T
    return out

def blocks(p,mf,mu):
    """bloques normales h0,T (espin z), ribbon magnetizado en x, SC en z"""
    W=p['W']; H0,T,y=ribbon(W,p['t']); n=2*W
    m=(mf['nu']-mf['nd'])/2; nbar=(mf['nu']+mf['nd'])/2
    U=p['U']; ons=p['F']*y+U*(nbar-.5)-mf['ef']-mu
    hR=np.kron(H0+np.diag(ons),s0)+np.kron(np.diag(-U*m),sx)
    TR=np.kron(T,s0)
    h=tmd_hops(p); nS=2*W; S0=np.zeros((nS,nS)); TS=np.zeros((nS,nS))
    for j in range(W):
        J=slice(2*j,2*j+2); S0[J,J]+=(p['eps2']-p['mu_s'])*np.eye(2); TS[J,J]+=h[0].T
        if j<W-1:
            K=slice(2*j+2,2*j+4)
            # x(B_j) = a/2 (j par), 0 (j impar) => vecinos arriba a +-a/2
            if j%2==0: right,left=(1,0)   # celda de la fila superior a la derecha/izq
            else:      right,left=(0,-1)
            for cell,ang in ((right,60),(left,120)):
                M=h[ang]                  # <r|H|r+R> 
                if cell==0: S0[J,K]+=M; S0[K,J]+=M.T
                elif cell==1: TS[K,J]+=M.T      # T[a,b]: a en n+1, b en n
                else: TS[J,K]+=M                # J en n, K en n-1
    L=np.kron(np.eye(W),np.array([[0,1j],[-1j,0]]))*p['lam']
    hS=np.kron(S0,s0)+np.kron(L,sz); TS=np.kron(TS,s0)
    V=np.zeros((n,nS))
    for j in range(W): V[2*j+1,2*j:2*j+2]=p['w']
    V=np.kron(V,s0)
    N=2*n+2*nS
    h0=np.zeros((N,N),complex); h0[:2*n,:2*n]=hR; h0[2*n:,2*n:]=hS; h0[:2*n,2*n:]=V; h0[2*n:,:2*n]=V.T
    # T convencion ribbon: H(k)=H0+T e^{ik}: T[a,b]=<a,n|H|b,n+1>; TS arriba usa <n+1|H|n> => transponer
    TT=la.block_diag(TR,TS.T.conj()).astype(complex)
    D=np.zeros((N,N)); D[2*n:,2*n:]=p['Delta']*np.kron(np.eye(nS),isy)
    return h0,TT,D

def bdg_k(h0,T,D,k):
    f=lambda q: h0+T*np.exp(1j*q)+T.conj().T*np.exp(-1j*q)
    return np.block([[f(k),D],[D.conj().T,-f(-k).conj()]])

def pf_sign(H):
    """signo del Pfaffiano en un momento invariante"""
    n=len(H)//2; I=np.eye(n); Om=np.block([[I,I],[-1j*I,1j*I]])/np.sqrt(2)
    A=(-1j*(Om@H@Om.conj().T)); assert abs(A.imag).max()<1e-9; A=A.real; A=(A-A.T)/2
    S,Q=la.schur(A,output='real'); return np.sign(np.linalg.det(Q))*np.prod(np.sign(np.diag(S,1)[::2]))

def z2(h0,T,D): return int(pf_sign(bdg_k(h0,T,D,0))*pf_sign(bdg_k(h0,T,D,np.pi)))

def gap(h0,T,D,nk=1201,refine=3):
    n=len(h0); lo,hi=0,np.pi; best=9;
    ks=np.linspace(0,np.pi,nk)
    for r in range(refine+1):
        e=np.array([np.linalg.eigvalsh(np.array([bdg_k(h0,T,D,k) for k in c]))[:,n] for c in np.array_split(ks,max(1,len(ks)//200))],dtype=object)
        e=np.concatenate(e).astype(float); 
        if r==0:
            idx=[i for i in range(len(ks)) if (i==0 or e[i]<=e[i-1]) and (i==len(ks)-1 or e[i]<=e[i+1])]
            cand=sorted(idx,key=lambda i:e[i])[:12]; dk=ks[1]-ks[0]; cs=ks[cand]
        else:
            e=e.reshape(len(cs),-1); K=ks.reshape(len(cs),-1); j=e.argmin(1); cs=K[np.arange(len(cs)),j]; dk/=10
        best=min(best,e.min()); ks=np.concatenate([np.linspace(c-dk,c+dk,21) for c in cs])
    return best

def finite(h0,T,D,L,nev=8):
    N=len(h0); I=sp.identity(L); up=sp.diags([np.ones(L-1)],[1],shape=(L,L))
    h=sp.kron(I,h0)+sp.kron(up,T)+sp.kron(up.T,T.conj().T); d=sp.kron(I,D)
    H=sp.bmat([[h,d],[d.conj().T,-h.conj()]]).tocsr()
    # reordenar por celda para banda angosta
    idx=(np.arange(L)[:,None,None]*N+np.arange(N)[None,None,:]+np.array([0,L*N])[None,:,None]).ravel()
    H=H[idx][:,idx].tocsc()
    e,v=sla.eigsh(H,k=nev,sigma=1e-9,which='LM'); o=np.argsort(abs(e)); 
    return e[o],(abs(v[:,o])**2).reshape(L,2*N,-1).sum(1)
