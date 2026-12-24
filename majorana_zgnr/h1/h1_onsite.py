"""H1: para que energia de sitio del SC la tira desnuda cruza E_F en ~0.41 y ~0.47 pi (Ma v3 Fig. 2b), con variantes de armado."""
from zgnr_bdg import *
import zgnr_bdg as Z
mf=scf(dict(P)); ks=np.linspace(0,np.pi,601); n=12; orig=Z.tmd_hops
# variantes de armado
def var(v):
    def f(p):
        h=orig(p)
        if v=='traspuesta': return {a:m.T for a,m in h.items()}
        if v=='sin rotar': return {a:(h[0] if a in(0,60,300) else h[0].T) for a in h}
        if v=='hopping negativo': return {a:-m for a,m in h.items()}
        if v=='120<->60 cruzados': return {**h,60:h[120],120:h[60],240:h[300],300:h[240]}
        return h
    return f
for v in ('normal','traspuesta','sin rotar','hopping negativo','120<->60 cruzados'):
    Z.tmd_hops=var(v)
    for lam in (.2,.1):
        h,T,D=Z.blocks(dict(P,eps2=0,mu_s=0,lam=lam),mf,0); a,t=h[n:,n:],T[n:,n:]
        E=np.linalg.eigvalsh(np.array([a+t*np.exp(1j*k)+t.conj().T*np.exp(-1j*k) for k in ks])); o=[]
        for e in np.arange(-3,3,.02):
            X=np.sign(E-e); c=sorted(ks[j]/np.pi for i in range(12) for j in np.where(np.diff(X[:,i]))[0])
            if len(c)==2 and abs(c[0]-.41)<.03 and abs(c[1]-.47)<.03: o.append((round(float(e),2),round(float(c[0]),3),round(float(c[1]),3)))
        print(v,lam,'E_F efectivo del SC:',o[:12])
