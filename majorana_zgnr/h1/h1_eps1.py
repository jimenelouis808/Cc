"""H1: hipotesis e0 = +-(eps1-mu') = +-0.046 eV. Barrido SOLO discreto (nada continuo ajustado); cierres y kF filtran, la curva Eg(mu) decide."""
import itertools
from h1_valida import *
import zgnr_bdg as Z
orig=Z.tmd_hops; S1=np.diag([1.,-1.])
ROT={'C3':lambda h:h,'C3 inv':lambda h:{**h,60:h[60].T,120:h[120].T,0:h[0].T},'60<->120':lambda h:{**h,60:h[120],120:h[60]},'trasp60':lambda h:{**h,60:h[60].T},'trasp120':lambda h:{**h,120:h[120].T},'trasp ambos':lambda h:{**h,60:h[60].T,120:h[120].T},
 'sin rotar':lambda h:{**h,60:h[0],120:h[0].T},'sin rotar b':lambda h:{**h,60:h[0],120:h[0]}}
# variantes de armado de los hoppings
def hop(c):
    t12,rot,sg=c[:3]
    def f(p):
        q=dict(p)
        if t12=='0': q['t12']=0.
        h=orig(q)
        if t12=='sim':   # t12 simetrico: [[t11,t12],[t12,t22]] girado igual
            E=np.array([[p['t11'],p['t12']],[p['t12'],p['t22']]]); co,s=-.5,3**.5/2; D=np.array([[co,s],[-s,co]]); h={0:E,120:D.T@E@D,60:(D@E@D.T).T}
        return {a:sg*m for a,m in ROT[rot](h).items()}
    return f
# arma el BdG de una combinación discreta
def arma(c,mu=0.):
    t12,rot,sg,e0,w,F,lam=c; Z.tmd_hops=hop(c)
    return blocks(dict(P,eps2=e0,mu_s=0,w=w,F=F,lam=lam),MF[F],mu)
# cierres y puntos de Fermi de una variante
def filtro(c):
    h,T=arma(c)[:2]; I=np.diag(R*1.); G=Hk(h,T,[0,np.pi])
    MU=np.arange(-.55,.5501,.005); s=np.prod([np.linalg.slogdet(g-MU[:,None,None]*I)[0].real for g in G],0); cl=(MU[:-1]+.0025)[np.diff(np.sign(s))!=0]
    K=abs(np.linalg.eigvalsh(Hk(h,T,KF*np.pi)+.23*I)).min(1)
    dc=max(abs(cl-b).min() for b in BL) if len(cl) else 9
    return c,dc,len(cl),K.max(),cl.round(3).tolist(),K.round(3).tolist()
KF=np.array([.410,.478,.831])
# nu y gap de una variante en un mu
def g2(a): c,m=a; b=arma(c,m); return z2(*b),gap(*b,nk=601,refine=3)/1e-3
# cálculo e impresión de resultados
if __name__=='__main__':
    C=list(itertools.product(('anti','sim','0'),ROT,(1,-1),(-1.,1.104,-1.104,.046,-.046,0.),(.1,.1*2**.5),(-.12,.12),(.2,.1)))
    with ProcessPoolExecutor(4) as ex:
        A=sorted(ex.map(filtro,C,chunksize=16),key=lambda r:r[1]/.01+r[3]/.02+abs(r[2]-4))
        print(len(C),'casos'); print('mu',*['%+.3f'%m for m in MU]); print('Ma',*['%.3f'%e for e in EP])
        for r in A[:14]:
            print(r[0],'cierres',r[4],'|E| en kF',r[5]); q=list(ex.map(g2,[(r[0],m) for m in MU])); v=np.array([b for a,b in q])
            print('  ',*['%s%.3f'%('*' if a<0 else ' ',b) for a,b in q],'rms %.3f'%np.sqrt(((v-EP)**2).mean()),flush=True)
