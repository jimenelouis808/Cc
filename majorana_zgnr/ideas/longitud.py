"""Cuanto mide un Majorana en cada cinta? SC de dos orbitales INFINITO bajo la cinta (autoenergia exacta, sin filas finitas).
A energia cero el Majorana decae como v/D0: v es la velocidad de la cinta y D0 el apareamiento inducido a w=0 (sin renormalizar).
Cintas: ZGNR con campo (Ma et al.), ZGNR codopada N/B sin campo, y Janus (n,2) con un solo borde magnetico, tambien sin campo."""
import sys; sys.path.insert(0,'..')
from codopaje import *
from concurrent.futures import ProcessPoolExecutor
NQ=4096; A=2.46                                                # A: celda de la cinta en angstrom
DIR={0:(1,0),60:(.5,1),120:(-.5,1),180:(-1,0),240:(-.5,-1),300:(.5,-1)}

# autoenergia Sigma[r-r'] (espin x Nambu) de una hilera infinita de SC, en el gauge de posiciones
def sigma(p,k,w,filas,nq=NQ):
    q=2*np.pi*np.arange(nq)/nq; h=tmd_hops(p)
    def hn(k,q,s):                                              # H normal del SC para espin s
        M=np.zeros((len(q),2,2),complex)
        for a,(dx,dr) in DIR.items(): M+=np.exp(1j*(k*dx+q*dr))[:,None,None]*h[a]
        return M+(p['eps2']-p['mu_s'])*np.eye(2)+s*p['lam']*np.array([[0,1j],[-1j,0]])
    u=np.ones(2)*p['w']; out=np.zeros((filas,4,4),complex); neg=out.copy(); I=np.eye(2)
    for s in (0,1):                                             # bloques (espin s, hueco de espin contrario)
        sg=1-2*s; D=sg*p['Delta']*I; M=np.zeros((nq,4,4),complex)
        M[:,:2,:2]=hn(k,q,sg); M[:,2:,2:]=-hn(-k,-q,-sg).conj(); M[:,:2,2:]=D; M[:,2:,:2]=D
        G=np.linalg.inv(w*np.eye(4)-M); g=np.empty((nq,2,2),complex)
        for i,a in enumerate((u,-u)):
            for j,b in enumerate((u,-u)): g[:,i,j]=np.einsum('a,nab,b->n',a,G[:,2*i:2*i+2,2*j:2*j+2],b)
        ix=[s,2+1-s]
        for d in range(filas):
            out[d][np.ix_(ix,ix)]=np.tensordot(np.exp(1j*q*d),g,(0,0))/nq; neg[d][np.ix_(ix,ix)]=np.tensordot(np.exp(-1j*q*d),g,(0,0))/nq
    return out,neg

# cinta: dict con H (celda), T, on, mag, m celdas, y lista de atomos acoplados (atomo, celda, fila, desfase x)
def bdg_ef(p,c,K,w,sigmaon=True):
    n=len(c['on']); f=lambda q:c['H']+c['T']*np.exp(1j*q)+c['T'].conj().T*np.exp(-1j*q)
    X=np.kron(f(K)+np.diag(c['on']),s0)-np.kron(np.diag(c['mag']),sx); Y=-(np.kron(f(-K)+np.diag(c['on']),s0)-np.kron(np.diag(c['mag']),sx)).conj()
    M=la.block_diag(X,Y).astype(complex)
    if not sigmaon: return M
    at=c['ac']; R=max(a[2] for a in at)-min(a[2] for a in at)+1
    for j in range(c['m']):                                     # plegado de la celda m
        k=(K+2*np.pi*j)/c['m']; P1,N1=sigma(p,k,w,R)
        for a,ca,ra,xa in at:
            for b,cb,rb,xb in at:
                S=(P1[ra-rb] if ra>=rb else N1[rb-ra])*np.exp(1j*k*(ca+xa-cb-xb))/c['m']
                ia=[2*a,2*a+1,2*n+2*a,2*n+2*a+1]; ib=[2*b,2*b+1,2*n+2*b,2*n+2*b+1]; M[np.ix_(ia,ib)]+=S
    return M

# cintas ------------------------------------------------------------------------------------------------
def acopla(W,m,sub,n): return [(q*n+2*j+sub,q,j,(.5 if (j+sub)%2 else 0.) ) for q in range(m) for j in range(W)]
def zgnr(p,m=1,V=0.):
    s=scf_sc(p,m,V); W=p['W']; n=2*W; H0,T,y=ribbon(W,p['t']); H,TT,_=rep(H0,T,H0*0,m)
    on=s['v']+p['F']*np.tile(y,m)+p['U']*((s['nu']+s['nd'])/2-.5)-s['ef']
    return dict(H=H,T=TT,on0=on,mag=p['U']*(s['nu']-s['nd'])/2,m=m,ac=[(a,q,j,.5 if j%2==0 else 0.) for a,q,j,_ in acopla(W,m,1,n)])
def janus(p,W,nk=48,tol=1e-9):
    m=3; n=2*W; H0,T,y=ribbon(W,p['t']); H,TT,_=rep(H0,T,H0*0,m); N=n*m; H=np.pad(H,(0,3)); TT=np.pad(TT,(0,3))
    b0,b1=n-1,2*n-1                                             # bordes B de las celdas 0 y 1; anillo de benceno: A,A,B
    for i,j in ((b0,N),(b1,N+1),(N,N+2),(N+1,N+2)): H[i,j]=H[j,i]=-p['t']
    N+=3; sub=np.r_[np.tile([0,1],W*m),0,0,1]; s=np.where(sub==0,.25,-.25); a,b=.5+s,.5-s; ks=2*np.pi*(np.arange(nk)+.5)/nk
    Hk=H[None]+np.exp(1j*ks)[:,None,None]*TT+np.exp(-1j*ks)[:,None,None]*TT.T
    for it in range(4000):                                      # campo medio a semillenado (27 electrones para n=4)
        eu,vu=np.linalg.eigh(Hk+np.diag(p['U']*(b-.5))); ed,vd=np.linalg.eigh(Hk+np.diag(p['U']*(a-.5)))
        E=np.sort(np.r_[eu.ravel(),ed.ravel()]); ef=E[N*nk-1:N*nk+1].mean()
        x=((abs(vu)**2)*(eu<ef)[:,None,:]).sum((0,2))/nk; z=((abs(vd)**2)*(ed<ef)[:,None,:]).sum((0,2))/nk
        err=max(abs(x-a).max(),abs(z-b).max()); a=.7*a+.3*x; b=.7*b+.3*z
        if err<tol: break
    ac=[(q*n+2*j,q,j,0. if j%2==0 else .5) for q in range(m) for j in range(W)]+[(N-3+i,i,W,0. if W%2==0 else .5) for i in (0,1)]
    return dict(H=H,T=TT,on0=p['U']*((a+b)/2-.5)-ef,mag=p['U']*(a-b)/2,m=m,ac=ac,err=err,S=(a-b).sum(),borde=(a-b)[:N-3:n].mean())

# analisis: bandas de la cinta, puntos de Fermi, velocidad, nu, D0, gap real y longitud ------------------------
def bandas(c,K,s): return np.array([np.linalg.eigvalsh(c['H']+c['T']*np.exp(1j*q)+c['T'].conj().T*np.exp(-1j*q)+np.diag(c['on0']-s*c['mag'])) for q in K])
def tope(c):
    K=np.linspace(0,np.pi,201); N=len(c['on0']); E=[bandas(c,K,s) for s in (1,-1)]; h=[e[e<0].max() for e in E]; l=[e[e>0].min() for e in E]
    s=int(np.argmax(h)); banda=E[s][:,np.where(E[s][0]<0)[0].max()]
    return h,l,banda.max()-banda.min()
def analiza(a):
    nom,p,c,d=a; h,l,an=tope(c); mu=max(h)-d; c=dict(c,on=c['on0']-mu); K=np.linspace(0,np.pi,1201); kf=[]
    for s in (1,-1):
        E=bandas(c,K,s)-mu
        for b in range(E.shape[1]):
            for i in np.where(np.diff(np.sign(E[:,b])))[0]: kf.append((K[i]+(K[i+1]-K[i])*E[i,b]/(E[i,b]-E[i+1,b]),abs(E[i+1,b]-E[i,b])/(K[1]-K[0])*c['m'],s))
    if not kf: return nom,d,'sin puntos de Fermi'
    nu=int(pf_sign(bdg_ef(p,c,0.,0.))*pf_sign(bdg_ef(p,c,np.pi,0.))); r=[]
    n=2*len(c['on']); pos=lambda K,w: np.linalg.eigvalsh(bdg_ef(p,c,K,w))[n]      # n niveles negativos y n positivos
    # la autoenergia normal desplaza kF: barrido de toda la zona y refinado de los minimos mas bajos
    G=np.linspace(1e-6,np.pi-1e-6,49); e0=np.array([pos(q,0.) for q in G]); ix=[i for i in range(49) if e0[i]<=min(e0[max(i-1,0)],e0[min(i+1,48)])]
    can=[]
    for i in sorted(ix,key=lambda i:e0[i])[:3]:
        k1=G[i]; dk=G[1]-G[0]
        for _ in range(7):
            g=np.clip(np.linspace(k1-dk,k1+dk,9),1e-6,np.pi-1e-6); e=[pos(q,0.) for q in g]; k1=g[int(np.argmin(e))]; dk/=3.5
        can.append((min(e),k1))
    for (v,D0,k1) in [(max(x[1] for x in kf),*min(can))]:
        lo,hi=0.,p['Delta']*.999                    # gap: w = nivel(w), por biseccion
        for _ in range(11):
            w=(lo+hi)/2; x=np.linalg.eigvalsh(bdg_ef(p,c,k1,w)); x=x[n]
            if x>w: lo=w
            else: hi=w
        r.append((v,D0/p['Delta'],lo/p['Delta'],v*A/10/max(D0,1e-9)))
    return nom,d,nu,len(kf),max(x[0] for x in r)*A,min(x[1] for x in r),min(x[2] for x in r),max(x[3] for x in r),an
def tabla(J):
    print('%-30s %6s %3s %3s %8s %8s %8s %8s'%('cinta','d(eV)','nu','nF','v(eV A)','D0/Delta','gap/Delta','xi(nm)'))
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(analiza,J): print('%-30s %6.3f %s'%(x[0],x[1],x[2]) if len(x)<4 else '%-30s %6.3f %+3d %3d %8.2f %8.3f %8.3f %8.0f'%x[:8],flush=True)
if __name__=='__main__':
    p=dict(P); q=dict(P,F=0.); L=[('ZGNR F=.12',p,zgnr(p)),('N/B m=3 V=.5',q,zgnr(q,3,.5)),('N/B m=4 V=1',q,zgnr(q,4,1.)),('Janus (4,2)',q,janus(q,4)),('Janus (5,2)',q,janus(q,5))]
    for n,_,c in L:
        h,l,an=tope(c); print('%-14s topes VB %.3f %.3f  fondos CB %.3f %.3f'%(n,*h,*l),'S=%.3f borde=%.3f err=%.0e'%(c['S'],c['borde'],c['err']) if 'S' in c else '')
    # cada fila lleva su control: con lam=0 un cable de un solo espin no puede abrir gap
    a=[float(x) for x in sys.argv[1:]] or [.1,.06,.02]
    tabla([('%s w=%.2f lam=%.1f'%(n,w,l),dict(pp,w=w,lam=l),c,d) for w in a for n,pp,c in (L[0],L[2],L[3],L[4]) for d,l in ((.1,.2),(.2,.2),(.1,0.))])
