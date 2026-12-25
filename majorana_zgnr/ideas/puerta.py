"""Una puerta electrica en vez del escalon? El apareamiento inducido cambia de signo con el nivel de Fermi (NbSe2 plano y uniforme).
signo: D0(d) con signo para varios giros y formas del salto. pared: cadena de prueba con Delta(k) que cambia de signo y mu en rampa."""
import sys
from nbse2 import *
SK=((.45,0.,.02),(.45,-.5,.02),(.9,0.,.02))
def D0(a):                                                      # las tres formas del salto comparten la diagonalizacion del NbSe2
    c,(X,Y),d,phi,ny=a; F,nF=fermi(c,d); D=5e-4
    if nF!=1: return [np.nan]*3
    k,v,u=F[0]; Lc=c['m']*AG; ky=np.linspace(-3.,3.,ny); C,Q=np.cos(phi),np.sin(phi); S=[Salto(*x) for x in SK]; o=np.zeros(3)
    for n in range(-3*c['m'],3*c['m']+1):
        kx=(k+2*np.pi*n)/Lc
        if abs(kx)>2.6: continue
        px,py=C*kx+Q*ky,-Q*kx+C*ky; f=(np.exp(-1j*(kx*X[:,None]+ky*Y[:,None])).T@u)[:,None]; T=[s.T(px,py)*f for s in S]
        if max(abs(t).max() for t in T)<1e-5: continue
        for s in (1,-1):
            e,V=np.linalg.eigh(h3(px,py,s)); z=.5*s*D/(e*e+D*D)
            for i,t in enumerate(T): o[i]+=(abs(np.einsum('nib,ni->nb',V.conj(),t))**2*z).sum()
    return o*(ky[1]-ky[0])/2/np.pi/(AG*OS)/c['m']*1e3
def signo(i,ang):
    n,c,x=cintas()[i]; ds=np.arange(.01,.261,.01); J=[(c,x,d,np.radians(g),30001) for g in ang for d in ds]
    with ProcessPoolExecutor(2) as ex: R=np.array(list(ex.map(D0,J))).reshape(len(ang),-1,3)
    print(n,'D0 (meV) con signo; d (meV):',' '.join('%5.0f'%(d*1e3) for d in ds))
    for g,r in zip(ang,R):
        for sk,f in zip(SK,r.T): print('giro %4.1f delta=%.2f Vpi=%+.1f       '%(g,*sk[:2]),' '.join('%+5.1f'%x for x in f))
# cadena de un solo espin: Delta(k)=D(sin k + r sin 2k), cambia de signo en cos k=-1/2r; mu pasa de un lado a otro en una rampa
def pared(N=1600,D=.1,r=1.):
    for nom,kl,kr in (('mismo signo',1.2,1.5),('signo opuesto',1.2,2.6)):
        for a in (1,20,60):
            for dis in (0.,.1):
                x=np.arange(N)-N/2; f=.5*(1+np.tanh(x/a)); mu=-2*np.cos(kl)*(1-f)-2*np.cos(kr)*f+dis*np.random.default_rng(1).uniform(-1,1,N)
                h=np.diag(-mu)-np.eye(N,k=1)-np.eye(N,k=-1); P=D/2*(np.eye(N,k=1)-np.eye(N,k=-1))+D*r/2*(np.eye(N,k=2)-np.eye(N,k=-2))
                A=h+P; U,s,V=np.linalg.svd(A); o=np.argsort(s)[:4]; c=[(abs(U[:,i][N//4:3*N//4])**2).sum()/2+(abs(V[i][N//4:3*N//4])**2).sum()/2 for i in o]   # H=[[h,P],[-P,-h]] real: E=valores singulares de h+P
                print('%-14s rampa=%3d desorden=%.1f  E/D: %s  peso central: %s'%(nom,a,dis,' '.join('%.1e'%(s[i]/D) for i in o),' '.join('%.2f'%y for y in c)))
if __name__=='__main__':
    if sys.argv[1]=='pared': pared()
    else: signo(int(sys.argv[2]),[float(g) for g in sys.argv[3].split(',')])
