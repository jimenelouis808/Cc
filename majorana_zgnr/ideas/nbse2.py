"""Cable de grafeno sobre NbSe2 REAL (tres orbitales, SOC y red propios) en vez del SC de Ma et al.
Segundo orden en el acoplamiento, proyectado en la banda de la cinta que cruza EF. Redes inconmensurables: se conserva el momento
a lo largo del cable modulo su red, y el transversal es libre. Parametros de NbSe2: arXiv:1906.01922, tabla II.
Acoplamiento: |t| en el punto K del grafeno = 20 meV (Gani et al., 1903.00475); la forma en r es un SUPUESTO que se barre."""
import sys
from longitud import *
from scipy.special import jv
AG,AS,HNB,ACC=2.46,3.44,5.2,2.46/np.sqrt(3)                    # celdas del grafeno y NbSe2; altura C-Nb (3.57 + medio NbSe2), en A
OG,OS=AG**2*np.sqrt(3)/2,AS**2*np.sqrt(3)/2
N3=dict(zip('t0 t1 t2 t11 t12 t22 e1 e2 lam u0 u1 u2 u11 u12 u22 r0 r1 r2 r11 r12'.split(),
  (-.2399,.3245,.3389,.2608,.2918,-.0511,1.5047,1.9518,.1372,.0686,-.0421,.0105,.0919,-.0254,-.1127,.0098,-.0727,.0101,.0365,.0871)))

# hamiltoniano normal de NbSe2 (orbitales z2, xy, x2-y2) para espin s
def h3(kx,ky,s,lam=None,q=N3):
    a,b=kx*AS/2,np.sqrt(3)*ky*AS/2; c,S=np.cos,np.sin; r3=np.sqrt(3); g=lambda n:q[n]; H=np.zeros((len(a),3,3),complex)
    H[:,0,0]=g('e1')+2*g('t0')*(2*c(a)*c(b)+c(2*a))+2*g('r0')*(2*c(3*a)*c(b)+c(2*b))+2*g('u0')*(2*c(2*a)*c(2*b)+c(4*a))
    H[:,0,1]=2j*g('t1')*(S(2*a)+S(a)*c(b))-2*r3*g('t2')*S(a)*S(b)+2*(g('r1')+g('r2'))*S(3*a)*S(b)-2*r3*g('u2')*S(2*a)*S(2*b)\
        +2j*(g('r1')-g('r2'))*S(3*a)*c(b)+2j*g('u1')*S(2*a)*(2*c(2*a)+c(2*b))
    H[:,0,2]=2j*r3*g('t1')*c(a)*S(b)+2*g('t2')*(c(2*a)-c(a)*c(b))-2/r3*(g('r1')+g('r2'))*(c(3*a)*c(b)-c(2*b))+2*g('u2')*(c(4*a)-c(2*a)*c(2*b))\
        +2j/r3*(g('r1')-g('r2'))*S(b)*(c(3*a)+2*c(b))+2j*r3*g('u1')*c(2*a)*S(2*b)
    H[:,1,1]=g('e2')+g('t11')*(c(a)*c(b)+2*c(2*a))+3*g('t22')*c(a)*c(b)+4*g('r11')*c(3*a)*c(b)+2*(g('r11')+r3*g('r12'))*c(2*b)\
        +(g('u11')+3*g('u22'))*c(2*a)*c(2*b)+2*g('u11')*c(4*a)
    H[:,2,2]=g('e2')+3*g('t11')*c(a)*c(b)+g('t22')*(c(a)*c(b)+2*c(2*a))+2*g('r11')*(2*c(3*a)*c(b)+c(2*b))+2/r3*g('r12')*(4*c(3*a)*c(b)-c(2*b))\
        +(3*g('u11')+g('u22'))*c(2*a)*c(2*b)+2*g('u22')*c(4*a)
    H[:,1,2]=r3*(g('t22')-g('t11'))*S(a)*S(b)+4j*g('t12')*S(a)*(c(a)-c(b))+4*g('r12')*S(3*a)*S(b)+r3*(g('u22')-g('u11'))*S(2*a)*S(2*b)\
        +4j*g('u12')*S(2*a)*(c(2*a)-c(2*b))
    for i,j in ((0,1),(0,2),(1,2)): H[:,j,i]=H[:,i,j].conj()
    L=(g('lam') if lam is None else lam)/2*s; H[:,1,2]+=-1j*L; H[:,2,1]+=1j*L
    return H

# salto pz(C)-d(Nb) de Slater-Koster y su transformada; normalizado a tK sobre la banda de NbSe2 en el punto K del grafeno
class Salto:
    def __init__(s,delta=.45,vpi=0.,tK=.02):
        s.d,s.v,s.esc=delta,vpi,1.; rho=np.linspace(0,18,3001); s.p=np.linspace(0,8,400); d=rho[1]
        z,g=s.radial(rho); s.f0=np.array([2*np.pi*d*(rho*jv(0,q*rho)*z).sum() for q in s.p]); s.f2=np.array([-2*np.pi*d*(rho*jv(2,q*rho)*g).sum() for q in s.p])
        q=np.array([4*np.pi/3/AG]); e,v=np.linalg.eigh(h3(q,0*q,1)); s.esc=tK/(abs((v[0,:,0].conj()*s.T(q,0*q)[0]).sum())/np.sqrt(OG*OS))
    def radial(s,rho):
        r=np.hypot(rho,HNB); n=HNB/r; V=np.exp(-(r-HNB)/s.d)*s.esc
        return V*(n*(n*n-(1-n*n)/2)+np.sqrt(3)*n*(1-n*n)*s.v),V*n*(1-n*n)*(np.sqrt(3)/2-s.v)
    def r(s,x,y):
        z,g=s.radial(np.hypot(x,y)); f=np.arctan2(y,x); return np.stack([z,g*np.sin(2*f),g*np.cos(2*f)],-1)
    def T(s,px,py):
        p=np.hypot(px,py); f=np.arctan2(py,px); a,b=(s.esc*np.interp(p,s.p,x) for x in (s.f0,s.f2)); return np.stack([a,b*np.sin(2*f),b*np.cos(2*f)],-1)

# posiciones de los atomos de cada cinta (A); el anillo de la Janus prolonga el panal
def posiciones(W,m,janus=False):
    X=[];Y=[]
    for q in range(m):
        for j in range(W): xa=0. if j%2==0 else AG/2; X+=[q*AG+xa,q*AG+AG/2-xa]; Y+=[1.5*ACC*j,1.5*ACC*j+ACC/2]
    if janus: x0=X[2*W-1]; y0=Y[2*W-1]+ACC; X+=[x0,x0+AG,x0+AG/2]; Y+=[y0,y0,y0+ACC/2]
    return np.array(X),np.array(Y)-np.mean(Y)

# banda de la cinta en el nivel de Fermi: kF, velocidad y vector propio
def fermi(c,d):
    h,l,_=tope(c); s=1 if h[0]>h[1] else -1; mu=max(h)-d; K=np.linspace(1e-4,np.pi-1e-4,2001); E=bandas(c,K,s)-mu; F=[]
    otro=bandas(c,K,-s)-mu; nF=(np.diff(np.sign(E),axis=0)!=0).sum()+(np.diff(np.sign(otro),axis=0)!=0).sum()
    for b in range(E.shape[1]):
        for i in np.where(np.diff(np.sign(E[:,b])))[0]:
            k=K[i]+(K[i+1]-K[i])*E[i,b]/(E[i,b]-E[i+1,b]); u=np.linalg.eigh(c['H']+c['T']*np.exp(1j*k)+c['T'].conj().T*np.exp(-1j*k)+np.diag(c['on0']-s*c['mag']))[1][:,b]
            F.append((k,abs(E[i+1,b]-E[i,b])/(K[1]-K[0])*c['m']*AG,u))
    return F,nF

# autoenergia proyectada: (anomala con signo, normal) a energia w; phi = giro del cristal; coh = suma coherente (solo phi=0)
def autoenergia(c,X,Y,k,u,S,w=(0.,),phi=0.,D=5e-4,lam=None,ny=80001,ymax=3.5,arm=6,coh=False,dy=0.):
    Lc=c['m']*AG; an=np.zeros(len(w)); no=an.copy(); G0=4*np.pi/np.sqrt(3)/AS
    ky=np.linspace(-ymax,ymax,ny) if not coh else G0*np.arange(ny)/ny; h=ky[1]-ky[0]; C,Q=np.cos(phi),np.sin(phi)
    for n in range(-arm*c['m'],arm*c['m']+1):
        kx=(k+2*np.pi*n)/Lc
        if abs(kx)>2.6: continue
        def amp(y): return S.T(C*kx+Q*y,-Q*kx+C*y)*(np.exp(-1j*(kx*X[:,None]+y*Y[:,None])).T@u)[:,None]
        A=amp(ky) if not coh else sum(amp(ky+m*G0)*np.exp(1j*m*G0*dy) for m in (-2,-1,0,1))
        for s in (1,-1):
            e,v=np.linalg.eigh(h3(C*kx+Q*ky,-Q*kx+C*ky,s,lam)); a=abs(np.einsum('nib,ni->nb',v.conj(),A))**2
            for i,x in enumerate(w):
                z=1/(x*x-e*e-D*D); an[i]+=-.5*s*D*(a*z).sum(); no[i]+=.5*x*(a*z).sum()
    f=h/2/np.pi/(Lc/c['m']*OS)/c['m']; return an*f,no*f

# gap por biseccion: x + |Sigma normal| = |Sigma anomala|, en el mejor k
def caso(a):
    nom,c,(X,Y),d,sk,phi,lam,D=a; F,nF=fermi(c,d); S=Salto(*sk); r=[]
    for k,v,u in F:
        d0=autoenergia(c,X,Y,k,u,S,phi=phi,D=D,lam=lam)[0][0]; w=D*np.array([.02,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.97]); an,no=autoenergia(c,X,Y,k,u,S,w,phi,D,lam)
        y=w-no-abs(an); g=np.interp(0,y,w) if y[0]<0 else 0.; r.append((v,d0,g/D,v/max(abs(d0),1e-12)/10,k))
    return nom,d,sk,phi,lam,nF,r
def punto(a):
    nom,c,(X,Y),d,sk,phi=a; F,nF=fermi(c,d); S=Salto(*sk); D=5e-4
    if nF!=1: return None                                       # solo un canal: caso topologico
    k,v,u=F[0]; w=D*np.array([.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9]); an,no=autoenergia(c,X,Y,k,u,S,w,phi,D,ny=40001,arm=3); y=w-no-abs(an)
    kx=(k+2*np.pi*np.arange(-8,9))/(c['m']*AG); kx=abs(kx[np.argmin(abs(kx-1.0))])
    return kx,v/abs(an[0])/10,np.interp(0,y,w)/D if y[0]<0 else 0.,abs(an[0])*w[0]/(D*abs(no[0]))
def imprime(J):
    with ProcessPoolExecutor(4) as ex:
        for nom,d,sk,phi,lam,nF,r in ex.map(caso,J):
            for v,d0,g,xi,k in r: print('%-11s d=%.2f delta=%.2f Vpi=%+.1f tK=%.3f giro=%4.1f lam=%s nF=%d kF=%.3f v=%.2f D0=%+8.4f meV gap/D=%.3f xi=%6.0f nm'%(nom,d,*sk,np.degrees(phi),'real' if lam is None else lam,nF,k,v,d0*1e3,g,xi),flush=True)
def cintas():
    p=dict(P); q=dict(P,F=0.); return [('ZGNR',zgnr(p),posiciones(3,1)),('N/B m=4',zgnr(q,4,1.),posiciones(3,4)),('Janus (4,2)',janus(q,4),posiciones(4,3,True)),('Janus (5,2)',janus(q,5),posiciones(5,3,True))]
if __name__=='__main__':
    L=cintas(); m=sys.argv[1]; J=[]
    if m=='tabla': J=[(n,c,x,d,(dl,vp,.02),0.,l,5e-4) for n,c,x in L for d in (.1,.2) for dl,vp,l in ((.45,0.,None),(.45,-.5,None),(.9,0.,None),(.45,0.,0.))]
    if m=='giro': J=[(n,c,x,.1,(.45,0.,.02),np.radians(g),None,5e-4) for n,c,x in (L[0],L[2]) for g in (0,5,10,15,20,25,30,45,60)]
    if m=='t': J=[(n,c,x,.1,(.45,0.,t),0.,None,5e-4) for n,c,x in L for t in (.01,.02,.04,.06,.1)]
    imprime(J)
    # mapa nivel de Fermi x giro: xi (nm), gap/Delta y polarizacion eta (1 = la cinta solo ve un espin del NbSe2)
    if m=='mapa':
        n,c,x=L[int(sys.argv[2])]; ang=[float(g) for g in sys.argv[3].split(',')]; ds=np.arange(.02,.301,.02); J=[(n,c,x,d,(.45,0.,.02),np.radians(g)) for g in ang for d in ds]
        with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv)>4 else 4) as ex: R=list(ex.map(punto,J))
        for i,g in enumerate(ang):
            f=R[i*len(ds):(i+1)*len(ds)]; print(n,'giro',g)
            for t,j,z in (('d (meV)',None,None),('kx (1/A)',0,'%6.3f'),('xi (nm)',1,'%6.0f'),('gap/D',2,'%6.2f'),('eta',3,'%6.2f')):
                print('  %-9s'%t+' '.join('%6.0f'%(d*1e3) if j is None else (z%min(r[j],99999) if r else '    --') for d,r in zip(ds,f)))
