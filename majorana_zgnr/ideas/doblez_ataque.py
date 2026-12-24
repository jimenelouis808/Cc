"""Doblez sobre SC Ising: que rompe el par de la esquina.
Resultado: ni inclinar el espin hasta 30 grados ni girarlo en el plano en un brazo lo separan; Rashba si, de forma continua."""
import doblez as d
from doblez import *
B=dict(L=80,mu_c=-1.,w=1.,lam=.3,mu_s=1.)                      # parametros elegidos antes, por el gap de la cadena recta

# versión ampliada: espin (theta,phi) distinto en cada brazo y Rashba en el SC
def H2(L,giro,mu_c,w,lam,mu_s,th=np.pi/2,ph1=0.,ph2=0.,rash=0.,**k):
    M,N,n,m=H(L,giro,mu_c=mu_c,w=w,lam=lam,mu_s=mu_s); h=M[:N,:N].tolil(); D=M[:N,N:]; ch=cadena(L,giro); S={}
    for a,b in ch:
        for i in range(-7,8):
            for j in range(-7,8):
                if abs(i+j)<=7: S.setdefault((a+i,b+j),len(S))
    f=[np.array([np.cos(th/2),np.sin(th/2)*np.exp(1j*(ph1 if q<=L else ph2))]) for q in range(m)]
    for q,c in enumerate(ch):
        i=S[c]; K=2*n+q
        for s in (0,1): h[2*i+s,K]=w*f[q][s]; h[K,2*i+s]=w*np.conj(f[q][s])
        if q: x=-(np.conj(f[q])@f[q-1]); h[K,K-1]=x; h[K-1,K]=np.conj(x)
    if rash:
        for (a,b),i in S.items():
            for q in range(6):
                j=S.get((a+D6[q][0],b+D6[q][1]))
                if j is not None:
                    t=np.pi*q/3; X=1j*rash*np.array([[0,np.sin(t)+1j*np.cos(t)],[np.sin(t)-1j*np.cos(t),0]])   # i r (sx dy - sy dx)
                    for s in (0,1):
                        for u in (0,1): h[2*i+s,2*j+u]+=X[s,u]
    h=h.tocsr(); return sp.bmat([[h,D],[D.conj().T,-h.conj()]]).tocsc(),N,n,m
D6=d.D
# niveles más bajos, en unidades de Delta
def c2(a):
    nom,kw=a; M,N,n,m=H2(**{**B,**kw}); assert abs(M-M.conj().T).max()<1e-10
    e,v=sla.eigsh(M,k=10,sigma=1e-7); return nom,np.sort(abs(e))[::2]/.3
# cálculo e impresión de resultados
if __name__=='__main__':
    J=[]
    for g in (1,2): 
        J+=[('%d: base'%(60*g),dict(giro=g))]+[('%d: inclinado %d fuera del plano'%(60*g,x),dict(giro=g,th=np.pi/2-np.radians(x))) for x in (5,15,30)]
        J+=[('%d: Rashba %.2f'%(60*g,r),dict(giro=g,rash=r)) for r in (.03,.1)]+[('%d: espin del 2o brazo a %d'%(60*g,x),dict(giro=g,ph2=np.radians(x))) for x in (45,90,135,175)]
    J+=[('recta: inclinado 15',dict(giro=0,th=np.pi/2-np.radians(15))),('recta: Rashba 0.1',dict(giro=0,rash=.1))]
    with ProcessPoolExecutor(4) as ex:
        for nom,e in ex.map(c2,J): print('%-36s'%nom,e[:4].round(5),flush=True)
