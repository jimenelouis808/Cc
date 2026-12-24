"""Convergencia con el ancho del superconductor: e filas extra de SC a cada lado de la cinta."""
from zgnr_bdg import *
from codopaje import rep, scf_sc
def blocks_wide(p,on,mag,e,m=1):
    """on: energia de sitio (mu incluido), mag: U*m por sitio; longitud 2W*m"""
    W=p['W']; n=2*W; R=W+2*e; nS=2*R; H0,T,y=ribbon(W,p['t']); h=tmd_hops(p)
    S0=np.zeros((nS,nS)); TS=np.zeros((nS,nS))
    for r in range(R):
        j=r-e; J=slice(2*r,2*r+2); S0[J,J]+=(p['eps2']-p['mu_s'])*np.eye(2); TS[J,J]+=h[0]
        if r<R-1:
            K=slice(2*r+2,2*r+4); right,left=(1,0) if j%2==0 else (0,-1)
            for c,a in ((right,60),(left,120)):
                M=h[a]
                if c==0: S0[J,K]+=M; S0[K,J]+=M.T
                elif c==1: TS[J,K]+=M
                else: TS[K,J]+=M.T
    L=np.kron(np.eye(R),np.array([[0,1j],[-1j,0]]))*p['lam']
    V=np.zeros((n,nS))
    for j in range(W): V[2*j+1,2*(j+e):2*(j+e)+2]=p['w']
    M=2*n+2*nS; h0=np.zeros((M,M),complex)
    h0[:2*n,:2*n]=np.kron(H0,s0); h0[2*n:,2*n:]=np.kron(S0,s0)+np.kron(L,sz); h0[:2*n,2*n:]=np.kron(V,s0); h0[2*n:,:2*n]=np.kron(V,s0).T
    TT=la.block_diag(np.kron(T,s0),np.kron(TS,s0)).astype(complex); D=np.zeros((M,M)); D[2*n:,2*n:]=p['Delta']*np.kron(np.eye(nS),isy)
    H,TT,D=rep(h0,TT,D,m) if m>1 else (h0,TT,D)
    for i in range(n*m):
        c,r=divmod(i,n); q=c*M+2*r; H[q:q+2,q:q+2]+=on[i]*s0-mag[i]*sx
    return H,TT,D
def sites(p,s,m,mu,v=0):
    y=np.tile(ribbon(p['W'],p['t'])[2],m)
    return v+p['F']*y+p['U']*((s['nu']+s['nd'])/2-.5)-s['ef']-mu, p['U']*(s['nu']-s['nd'])/2
if __name__=='__main__':
    import time
    p=dict(P); mf=scf(p); b=blocks_wide(p,*sites(p,mf,1,-.25),0); b0=blocks(p,mf,-.25)
    print('control',gap(*b)/1e-3,gap(*b0)/1e-3,abs(bdg_k(*b,.7)-bdg_k(*b0,.7)).max())
    mus=(-.03,-.05,-.1,-.15,-.2,-.25,-.3,-.35,-.4,-.44)
    for e in (0,1,2,4,8,14):
        t=time.time(); r=[]
        for mu in mus: b=blocks_wide(p,*sites(p,mf,1,mu),e); r.append('%+d/%.3f'%(z2(*b),gap(*b,nk=801,refine=2)/1e-3))
        print('filas SC',3+2*e,*r,'%.0fs'%(time.time()-t),flush=True)
    k=np.linspace(0,np.pi,4001); H0,T,y=ribbon(3,2.88); on,mg=sites(p,mf,1,-.25)
    E=[np.linalg.eigvalsh(H0+T*np.exp(1j*q)+T.T*np.exp(-1j*q)+np.diag(on+s*mg)) for q in k for s in (1,)]; E2=[np.linalg.eigvalsh(H0+T*np.exp(1j*q)+T.T*np.exp(-1j*q)+np.diag(on-mg)) for q in k]
    for X in (np.array(E),np.array(E2)):
        for i in range(6):
            for j in np.where(np.diff(np.sign(X[:,i])))[0]: v=abs(X[j+1,i]-X[j,i])/(k[1]-k[0]); print('kF/pi %.3f v=%.3f eV*celda; xi=v/(0.111 meV)=%.0f celdas=%.2f um'%(k[j]/np.pi,v,v/1.11e-4,v/1.11e-4*2.46e-4))
