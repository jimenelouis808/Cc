"""H1: que tira de SC (hoppings, rotacion, lambda) cruza E_F SOLO en 0.410 y 0.478 pi, como Ma v3 Fig. 2b; se informa la energia de sitio necesaria."""
import itertools, numpy as np
from zgnr_bdg import P
MAT={'MoS2':(.218,.338,.057),'WS2':(.286,.384,-.061),'MoSe2':(.211,.290,.130),'WSe2':(.263,.329,.034),'MoTe2':(.207,.239,.252),'WTe2':(.233,.270,.190)}
# hoppings según simetría y rotación
def hops(t,sim,rot):
    a,b,c=t; E=np.array([[a,b],[-b,c]]) if sim=='anti' else np.array([[a,b],[b,c]]) if sim=='sim' else np.array([[a,0],[0,c]])
    co,s=-.5,3**.5/2; D=np.array([[co,s],[-s,co]])
    if rot=='C3': h={0:E,120:D.T@E@D,240:D@E@D.T}
    elif rot=='C3 inversa': h={0:E,120:D@E@D.T,240:D.T@E@D}
    elif rot=='ninguna': h={0:E,120:E,240:E}
    elif rot=='ninguna, 60=0': h={0:E,120:E.T,240:E.T}
    elif rot=='C6': # giro de 60 sin trasponer
        c6,s6=.5,3**.5/2; R=np.array([[c6,-s6],[s6,c6]]); h={0:E,120:R@R@E@R.T@R.T,240:(R.T@E@R).T}
    return h[0],h[240].T,h[120]     # +a, 60 grados, 120 grados
# bandas de la tira de SC de W filas
def tira(h,lam,sc,W,ks):
    e0,e60,e120=(sc*x for x in h); L=np.array([[0,1j],[-1j,0]])*lam; n=2*W; H=np.zeros((2,len(ks),n,n),complex)
    for s in (0,1):
        for r in range(W):
            J=slice(2*r,2*r+2); H[s,:,J,J]=0
            H[s][:,J,J]+=e0[None]*np.exp(1j*ks)[:,None,None]+e0.T[None]*np.exp(-1j*ks)[:,None,None]+(1-2*s)*L
            if r<W-1:
                K=slice(2*r+2,2*r+4); M=e60[None]*np.exp(.5j*ks)[:,None,None]+e120[None]*np.exp(-.5j*ks)[:,None,None]
                H[s][:,J,K]+=M; H[s][:,K,J]+=M.conj().transpose(0,2,1)
    return np.linalg.eigvalsh(H)
# cálculo e impresión de resultados
if __name__=='__main__':
    ks=np.linspace(0,1,1001)*np.pi; R=[]
    for (m,t),sim,rot,lam,sc,W in itertools.product(MAT.items(),('anti','sim','diag'),('C3','C3 inversa','ninguna','ninguna, 60=0','C6'),(0,.1,.2,.4),(1,2),(3,)):
        if m!='MoS2' and (sc!=1 or lam!=.2): continue
        E=tira(hops(t,sim,rot),lam,sc,W,ks).transpose(1,0,2).reshape(len(ks),-1)
        a,b=E[410],E[478]
        for x in a:
            for y in b:
                if abs(x-y)<.03:
                    e=(x+y)/2; c=sorted({round(j/1000,3) for i in range(E.shape[1]) for j in np.where(np.diff(np.sign(E[:,i]-e)))[0]})
                    if max(min(abs(q-.41),abs(q-.478)) for q in c)<.015 and len(c)>1: R.append((m,sim,rot,lam,sc,round(float(e),3),c))
    for r in dict.fromkeys(map(str,R)): print(r)
    print(len(R),'coincidencias')
