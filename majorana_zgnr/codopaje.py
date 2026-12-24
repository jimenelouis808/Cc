"""Piloto: N en un borde y B en el opuesto, cada m celdas, SIN campo externo (F=0).
V = potencial de sitio efectivo del dopante (parametro libre: debe salir de DFT)."""
from zgnr_bdg import *
def rep(h0,T,D,m):
    up=np.diag(np.ones(m-1),1); I=np.eye(m); c=np.zeros((m,m)); c[-1,0]=1
    H=np.kron(I,h0)+np.kron(up,T)+np.kron(up.T,T.conj().T)
    return H,np.kron(c,T),np.kron(I,D)
def scf_sc(p,m,V,nk=60,it=3000,tol=1e-8,mix=.25):
    H0,T,y=ribbon(p['W'],p['t']); n=len(y); H,TT,_=rep(H0,T,H0*0,m); N=n*m
    v=np.zeros(N); v[0]=-V; v[n*(m//2)+n-1 if m>1 else n-1]=V      # N abajo, B arriba (escalonados)
    ks=2*np.pi*(np.arange(nk)+.5)/nk
    Hk=H[None]+np.exp(1j*ks)[:,None,None]*TT+np.exp(-1j*ks)[:,None,None]*TT.T+np.diag(v+p['F']*np.tile(y,m))
    s=np.where(np.arange(N)%2==0,.2,-.2); a,b=.5+s,.5-s
    for i in range(it):
        eu,vu=np.linalg.eigh(Hk+np.diag(p['U']*(b-.5))); ed,vd=np.linalg.eigh(Hk+np.diag(p['U']*(a-.5)))
        ef=np.sort(np.r_[eu.ravel(),ed.ravel()])[N*nk-1:N*nk+1].mean()
        x=((abs(vu)**2)*(eu<ef)[:,None,:]).sum((0,2))/nk; z=((abs(vd)**2)*(ed<ef)[:,None,:]).sum((0,2))/nk
        err=max(abs(x-a).max(),abs(z-b).max()); a=(1-mix)*a+mix*x; b=(1-mix)*b+mix*z
        if err<tol: break
    h=N//2
    return dict(nu=a,nd=b,ef=ef,v=v,err=err,ev=(eu.reshape(nk,-1)[:,h-1].max()-ef,ed.reshape(nk,-1)[:,h-1].max()-ef),gu=eu[:,h].min()-eu[:,h-1].max(),gd=ed[:,h].min()-ed[:,h-1].max())
def blocks_sc(p,s,m,mu):
    n=2*p['W']; z=np.full(n,.5); h0,T,D=blocks(dict(p,U=0,F=0),dict(nu=z,nd=z,ef=0),0)
    H,TT,DD=rep(h0,T,D,m); M=len(h0)
    mm=(s['nu']-s['nd'])/2; nb=(s['nu']+s['nd'])/2; y=np.tile(ribbon(p['W'],p['t'])[2],m); o=s['v']+p['F']*y+p['U']*(nb-.5)-s['ef']-mu
    for i in range(n*m):
        c,r=divmod(i,n); q=c*M+2*r; H[q:q+2,q:q+2]+=o[i]*s0-p['U']*mm[i]*sx
    return H,TT,DD
if __name__=='__main__':
    p=dict(P,F=0.)
    # control: m=2 sin dopante con F debe dar lo mismo que la celda simple
    q=dict(P); s=scf_sc(q,2,0.); print('control',round(gap(*blocks_sc(q,s,2,-.25),nk=601)/1e-3,4),z2(*blocks_sc(q,s,2,-.25)),flush=True)
    for m,Vs in ((3,(.5,1.,1.5)),(4,(.5,1.,1.5)),(6,(1.,2.,3.)),(8,(1.,2.,3.,5.))):
        for V in Vs:
            s=scf_sc(p,m,V); mg=abs(s['nu']-s['nd']).max()
            r=[]
            if mg>.02:
                for d in (.02,.05,.1,.15,.2):
                    mu=max(s['ev'])-d; b=blocks_sc(p,s,m,mu); r.append((d,z2(*b),round(gap(*b,nk=161,refine=2)/1e-3,3)))
            print(f"m={m} V={V} err={s['err']:.0e} m_max={mg:.3f} gap_up={s['gu']:.3f} gap_dn={s['gd']:.3f} tope_VB(up,dn)=({s['ev'][0]:.3f},{s['ev'][1]:.3f})",r,flush=True)
