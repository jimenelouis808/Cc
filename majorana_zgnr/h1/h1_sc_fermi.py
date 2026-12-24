"""H1: puntos de Fermi de la tira de SC desnuda segun la convencion (Ma v3 Fig. 2b: ~0.41 y ~0.47 pi)."""
import itertools
from zgnr_bdg import *
mf=scf(dict(P)); ks=np.linspace(0,np.pi,2001); n=12
for e2,ms,lam,st in itertools.product((0,2.104),(1.,-1.),(.2,.1),(1,)):
    h,T,D=blocks(dict(P,eps2=e2,mu_s=ms,lam=lam),mf,-.23); a,t=h[n:,n:],T[n:,n:]
    E=np.linalg.eigvalsh(np.array([a+t*np.exp(1j*k)+t.conj().T*np.exp(-1j*k) for k in ks]))
    print('eps2=%g mu_s=%g lam=%g'%(e2,ms,lam),sorted(round(ks[j]/np.pi,3) for i in range(12) for j in np.where(np.diff(np.sign(E[:,i])))[0]))
