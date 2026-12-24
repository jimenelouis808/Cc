"""H1: busqueda amplia de la tira de SC de Ma v3 (cruces 0.410 y 0.478 pi) con E_F del SC restringido a valores naturales."""
import itertools, numpy as np
from concurrent.futures import ProcessPoolExecutor
from h1_busca_sc import MAT
MAT=dict(MAT); MAT['MoS2-TNN']=(.085,.162,.073); MAT['MoS2-LDA?']=MAT['MoS2']
C60=(.5,3**.5/2)
# matriz de rotación
def rotm(th): c,s=np.cos(th),np.sin(th); return np.array([[c,-s],[s,c]])
ks=np.linspace(0,1,501)*np.pi
# recorre las combinaciones de un trabajo
def corre(m):
    a,b,c=MAT[m]; out=[]
    bases={'anti':np.array([[a,b],[-b,c]]),'sim':np.array([[a,b],[b,c]]),'diag':np.array([[a,0],[0,c]])}
    if m=='MoS2-LDA?': return []
    nat={}
    e2=2.104 if m!='MoS2-TNN' else 1.707
    for base,g in ((1.,"1"),(-1.,"-1"),(1-e2,"1-eps2"),(e2-1,"eps2-1"),(1+e2,"1+eps2"),(-e2,"-eps2"),(0.,"0")):
        for d,gn in ((0,''),(-.23,'+mu'),(.23,'-mu'),(1.44,'+U/2'),(-1.44,'-U/2'),(1.21,'+mu_b'),(-1.21,'-mu_b')): nat.setdefault(round(base+d,3),g+gn)
    for sim,a60,a120,T60,T120,dx,dy,lam,W,una in itertools.product(bases,range(0,360,60),range(0,360,60),(0,1),(0,1),(.5,1,2),(.5,1,2),(0,.1,.2,.4),(3,),(0,1)):
        E0=bases[sim]; f=lambda th,t:(lambda x:x.T if t else x)(rotm(np.radians(th))@E0@rotm(np.radians(th)).T)
        if sim!='anti' and (T60 or T120): continue
        if una and (a120 or T120): continue   # una sola diagonal entre filas
        M60=dy*f(a60,T60); M120=0*E0 if una else dy*f(a120,T120)
        n=2*W; L=np.array([[0,1j],[-1j,0]])*lam
        def H(k):
            h=np.zeros((len(k),n,n),complex); x=np.exp(1j*k)[:,None,None]
            for r in range(W):
                J=slice(2*r,2*r+2); h[:,J,J]=dx*(E0*x+E0.T*x.conj())+L
                if r<W-1:
                    K=slice(2*r+2,2*r+4); y=np.exp(.5j*k)[:,None,None]; g=M60*y+M120*y.conj(); h[:,J,K]=g; h[:,K,J]=g.conj().transpose(0,2,1)
            return np.linalg.eigvalsh(h)
        q=np.array([.410,-.410,.478,-.478])*np.pi; e=H(q); A=np.r_[e[0],e[1]]; B=np.r_[e[2],e[3]]
        for v,g in nat.items():
            if abs(A-v).min()<.012 and abs(B-v).min()<.012:
                X=np.concatenate([H(ks),H(-ks)],1); cr=sorted({round(j/500,3) for i in range(X.shape[1]) for j in np.where(np.diff(np.sign(X[:,i]-v)))[0]})
                if 1<len(cr)<=4 and max(min(abs(q-.41),abs(q-.478)) for q in cr)<.01: out.append((m,sim,a60,a120,T60,T120,'dx%g dy%g'%(dx,dy),'lam%g'%lam,'una' if una else 'dos',v,g,cr))
    return out
# cálculo e impresión de resultados
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(corre,['MoS2','MoS2-TNN','WS2','MoSe2','WSe2']):
            for x in r: print(*[y if not isinstance(y,list) else [float(z) for z in y] for y in x])
