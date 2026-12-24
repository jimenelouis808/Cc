"""H1: (a) control de gap() con malla k densa; (b) que convenciones discretas dan un pico cerca de mu=-0.25 y 0.149."""
import itertools, numpy as np
from concurrent.futures import ProcessPoolExecutor
from zgnr_bdg import *
MF={f:scf(dict(P,F=f)) for f in (.12,-.12)}
# gap con malla k densa, independiente de gap()
def denso(mu):
    # malla uniforme densa + minimo local refinado, sin usar gap()
    b=blocks(dict(P),MF[.12],mu); n=len(b[0]); ks=np.linspace(0,np.pi,24001)
    e=np.concatenate([np.linalg.eigvalsh(np.array([bdg_k(*b,k) for k in c]))[:,n] for c in np.array_split(ks,240)])
    h=b[0]; H=lambda k:h+b[1]*np.exp(1j*k)+b[1].conj().T*np.exp(-1j*k)
    # puntos de Fermi del sistema normal: cambios de signo de cada banda, con su peso en la cinta
    E=np.array([np.linalg.eigvalsh(H(k)) for k in ks[::12]]); kk=ks[::12]; fs=[]
    for i in range(n):
        for j in np.where(np.diff(np.sign(E[:,i])))[0]:
            x,v=np.linalg.eigh(H(kk[j])); fs.append((round(kk[j]/np.pi,3),round(float((abs(v[:12,i])**2).sum()),3)))
    return mu,gap(*b)/1e-3,e.min()/1e-3,ks[e.argmin()]/np.pi,fs
MUS=np.round(np.arange(-.45,-.04,.05),3)
# curva gap(mu) de una convención discreta
def conv(c):
    eps2,lam,ms,f,glob,Dl=c; r=[]
    for mu in MUS:
        q=dict(P,eps2=eps2,lam=lam,mu_s=ms+(mu if glob else 0),F=f,Delta=Dl); b=blocks(q,MF[f],mu); r.append((z2(*b),gap(*b,nk=401,refine=2)/Dl))
    return c,r
# cálculo e impresión de resultados
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        print('(a) mu, gap(), malla densa, k/pi, [(kF/pi, peso en cinta)]')
        for r in ex.map(denso,(-.25,-.16,-.14,-.13,-.12,-.1,-.06)): print('%+.2f %.4f %.4f %.4f'%r[:4],r[4],flush=True)
        print('(b) eps2 lam mu_s F mu_global Delta |',*MUS)
        for c,r in ex.map(conv,itertools.product((0.,2.104),(.1,.2),(1.,-1.),(.12,-.12),(0,1),(1e-3,.04))):
            i=list(MUS).index(-.25); top=[x if z==-1 else 0 for z,x in r]; j=int(np.argmax(top))
            m=('  <- pico' if abs(j-i)<=1 and top[j]>0 else '')+('  <- 0.149+-0.01' if r[i][0]==-1 and abs(r[i][1]-.149)<.01 else '')
            print(c,' '.join('%s%.3f'%('*' if z==-1 else ' ',x) for z,x in r)+m,flush=True)
