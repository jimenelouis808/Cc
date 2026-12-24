"""H1, ingenieria inversa del SC de Ma v3 con el estado normal.
1) En cada cierre mu_j (k=0 o pi) la energia de sitio e0 del SC sale exacta de un problema de autovalores (complemento de Schur).
2) Se exige un mismo e0 para los 4 cierres, se recalculan los cierres y 3) se comparan los puntos de Fermi con la Fig. 2b."""
import itertools, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from zgnr_bdg import *
import zgnr_bdg as Z
BL=np.array([-.360,-.047,.186,.498]); KF=np.array([.410,.478,.831]); orig=Z.tmd_hops; n=12
MAT={'MoS2':(.218,.338,.057),'WS2':(.286,.384,-.061),'MoSe2':(.211,.290,.130),'WSe2':(.263,.329,.034),'MoTe2':(.207,.239,.252),'WTe2':(.233,.270,.190),'MoS2-TNN':(.085,.162,.073)}
VAR={'C3':lambda h:h,'t12=0':lambda h:h,'60<->120':lambda h:{**h,60:h[120],120:h[60]},'sin rotar':lambda h:{**h,60:h[0],120:h[180]},'sin rotar b':lambda h:{**h,60:h[0],120:h[0]},
 'trasp. 60':lambda h:{**h,60:h[60].T},'trasp. 120':lambda h:{**h,120:h[120].T},'trasp. 60 y 120':lambda h:{**h,60:h[60].T,120:h[120].T}}
MF={f:scf(dict(P,F=f)) for f in (.12,-.12)}
# Hamiltoniano normal en k
def Hk(h,T,k): return h+T*np.exp(1j*k)+T.conj().T*np.exp(-1j*k)
# parte normal cinta+SC de una variante
def matriz(m,v,lam,w,F,hs):
    t=MAT[m]; Z.tmd_hops=lambda p:{a:hs*x for a,x in VAR[v](orig(p)).items()}
    return Z.blocks(dict(P,t11=t[0],t12=0. if v=='t12=0' else t[1],t22=t[2],mu_s=0,eps2=0,lam=lam,w=w,F=F),MF[F],0)[:2]
# recorre las combinaciones de un trabajo
def corre(a):
    m,v=a; out=[]
    for lam,w,F,g,hs in itertools.product((.2,.1),(.1,.1*2**.5),(.12,-.12),(0,1,-1),(1,2)):
        h,T=matriz(m,v,lam,w,F,hs); G=[Hk(h,T,k) for k in (0,np.pi)]
        J=[]                                                  # intervalos de e0 permitidos por cada cierre +-0.006 eV
        for mu in BL:
            q=[]
            for H in G:
                c=[-np.linalg.eigvalsh(H[n:,n:]-g*x*np.eye(n)-H[:n,n:].conj().T@np.linalg.solve(H[:n,:n]-x*np.eye(n),H[:n,n:])) for x in (mu-.006,mu,mu+.006)]
                c=np.array(c); q.append(np.c_[c.min(0)-.004,c.max(0)+.004])
            J.append(np.concatenate(q))
        es=np.arange(-4,4,.004); ok=np.ones(len(es),bool)
        for q in J: ok&=((es[:,None]>=q[:,0])&(es[:,None]<=q[:,1])).any(1)
        es=es[ok]; es=[es[i] for i in range(len(es)) if i==0 or es[i]-es[i-1]>.005 or i%4==0]
        for e in es:
            d=np.r_[np.zeros(n),np.full(n,e)]; dm=np.r_[np.ones(n),np.full(n,float(g))]
            MU=np.arange(-.55,.5501,.005); s=1
            for H in G: s=s*np.linalg.slogdet(H+np.diag(d)-MU[:,None,None]*np.diag(dm))[0].real
            c=(MU[:-1]+.0025)[np.diff(np.sign(s))!=0]
            if len(c)<4: continue
            r=max(abs(c-b).min() for b in BL)
            if r>.015: continue
            ks=np.linspace(0,np.pi,401); E=np.linalg.eigvalsh(np.array([Hk(h,T,k) for k in ks])+np.diag(d)+.23*np.diag(dm))
            kf=sorted(float(ks[j]/np.pi) for i in range(2*n) for j in np.where(np.diff(np.sign(E[:,i])))[0])
            rk=max(max(min(abs(q-KF)) for q in kf),max(min(abs(q-x) for q in kf) for x in KF)) if kf else 9
            out.append((round(rk,3),round(float(r),3),m,v,'lam=%g w=%.3f F=%+.2f mu_en_SC=%+d hop x%d e0=%.3f'%(lam,w,F,g,hs,e),c.round(3).tolist(),[round(q,3) for q in kf]))
    return out
# cálculo e impresión de resultados
if __name__=='__main__':
    t=time.time()
    with ProcessPoolExecutor(4) as ex: R=[x for r in ex.map(corre,itertools.product(MAT,VAR)) for x in r]
    print(len(R),'con los 4 cierres a <0.015 eV; %.0fs'%(time.time()-t))
    print('--- mejores por puntos de Fermi'); [print(*r) for r in sorted(R,key=lambda r:(r[0],r[1]))[:14]]
    print('--- mejores por cierres (exactamente 4)'); [print(*r) for r in sorted([r for r in R if len(r[5])==4],key=lambda r:(r[1],r[0]))[:14]]
