"""H1: de donde sale el gap 0.111 Delta y que convenciones alternativas lo llevan (o no) a 0.149."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from zgnr_bdg import *
from scipy.optimize import brentq
# bloques BdG de un juego de parámetros
def H(q,mu,mu_ref=None):
    return blocks(q,scf(q) if mu_ref is None else mu_ref,mu)
# nu y gap (en Delta) de un caso
def g(b,q): return z2(*b),gap(*b)/q['Delta']
# convenciones alternativas sin parámetros ajustados
def nat(nom):
    # convenciones alternativas "naturales": sin parametros continuos ajustados
    q=dict(P); mu=-.25; mf=scf(q)
    if nom=='mu tambien en el SC': q['mu_s']+=mu
    if nom=='mu tambien en el SC, signo +': q['mu_s']-=mu
    if nom=='SOC lam/2': q['lam']/=2
    if nom=='SOC 2lam': q['lam']*=2
    if nom=='mu_s signo opuesto': q['mu_s']*=-1
    if nom=='sin termino de carga nbar': mf=dict(mf,nu=mf['nu']-(mf['nu']+mf['nd'])/2+.5,nd=mf['nd']-(mf['nu']+mf['nd'])/2+.5)
    if nom=='E=0 sin restar ef': mf=dict(mf,ef=0)
    if nom=='magnetismo de F=0': mf=scf(dict(q,F=0.))
    if nom=='w*sqrt2 (combinacion normalizada)': q['w']*=2**.5
    if nom=='w/sqrt2': q['w']/=2**.5
    if nom=='mu desde tope VB': mu+=max(mf['eu'][:,q['W']-1].max(),mf['ed'][:,q['W']-1].max())-mf['ef']
    if nom=='F opuesto (SC bajo la otra subred)': q['F']*=-1; mf=scf(q)
    if nom=='F con a_CC=1.44': q['F']*=1.44/1.42; mf=scf(q)
    if nom=='F con a_CC=1.40': q['F']*=1.40/1.42; mf=scf(q)
    return (nom,)+g(blocks(q,mf,mu),q)
# nu y gap en un mu
def curva(mu): q=dict(P); return (mu,)+g(blocks(q,scf(q),mu),q)
# valor de un parámetro que da 0.149
def cruce(a):
    k,x0,x1=a
    def f(x):
        q=dict(P); q[k]=x; return gap(*blocks(q,scf(q),-.25),nk=601)/q['Delta']-.149
    try: return k,brentq(f,x0,x1,xtol=1e-5)
    except ValueError as e: return k,(f(x0)+.149,f(x1)+.149)
# cálculo e impresión de resultados
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        print('--- convenciones')
        for r in ex.map(nat,['base','mu tambien en el SC','mu tambien en el SC, signo +','SOC lam/2','SOC 2lam','mu_s signo opuesto','sin termino de carga nbar','E=0 sin restar ef','magnetismo de F=0','w*sqrt2 (combinacion normalizada)','w/sqrt2','mu desde tope VB','F opuesto (SC bajo la otra subred)','F con a_CC=1.44','F con a_CC=1.40']): print('%-38s nu=%+d %.4f'%r,flush=True)
        print('--- curva gap(mu)')
        for r in ex.map(curva,np.round(np.arange(-.5,.001,.02),3)): print('%+.2f nu=%+d %.4f'%r)
        print('--- valor de cada parametro que da 0.149')
        for r in ex.map(cruce,[('eps2',-.03,0.),('w',.1,.12),('lam',.17,.2),('F',.08,.12),('t11',.2,.25),('t12',.32,.37),('t22',.02,.08),('mu_s',1.,1.03)]): print(r)
    # mecanismo: minimos por punto de Fermi y niveles del SC desnudo alli
    q=dict(P); mf=scf(q); h,T,D=blocks(q,mf,-.25); ks=np.linspace(0,np.pi,6001)
    e=np.concatenate([np.linalg.eigvalsh(np.array([bdg_k(h,T,D,k) for k in c]))[:,len(h)] for c in np.array_split(ks,60)])/q['Delta']
    print('--- minimos'); n=4*q['W']
    for i in range(1,len(ks)-1):
        if e[i]<e[i-1] and e[i]<=e[i+1] and e[i]<1.2:
            Hk=h+T*np.exp(1j*ks[i])+T.conj().T*np.exp(-1j*ks[i]); s=np.linalg.eigvalsh(Hk[n:,n:]); E,v=np.linalg.eigh(Hk); j=abs(E).argmin()
            print('k/pi=%.4f gap=%.4f peso en cinta=%.3f SC desnudo mas cercano a E_F (eV):'%(ks[i]/np.pi,e[i],(abs(v[:n,j])**2).sum()),s[np.argsort(abs(s))[:4]].round(4))
    S=h[n:,n:]; TS=T[n:,n:]; b=np.array([np.linalg.eigvalsh(S+TS*np.exp(1j*k)+TS.conj().T*np.exp(-1j*k)) for k in ks[::10]])
    print('bandas SC (min,max):',[(round(x,3),round(y,3)) for x,y in zip(b.min(0),b.max(0))])
