"""H1: barrido discreto con el blanco correcto (mu=+0.25, Eg/Delta=0.14905; w=0.01 -> ~0.0027) y comparacion con la curva 2Eg(mu) de la Fig. 2d."""
import itertools
from concurrent.futures import ProcessPoolExecutor
from h1_huella import *
c0=np.load(__import__('os').path.join(__import__('os').path.dirname(__file__),'..','datos','ma_v3_fig2d.npy')); MU=np.array([-.45,-.4,-.25,-.22,-.15,0.,.1,.25,.3]); EP=np.interp(MU,c0[:,0],c0[:,1]-.007)/2
# nu y gap (en Delta) de un caso
def g(a): c,mu,w=a; b=arma(c,mu=mu,wb=w); return z2(*b),gap(*b,nk=601,refine=3)/1e-3
# evalúa una combinación en mu=+0.25
def f25(c): return (c,)+g((c,.25,.1))
# cálculo e impresión de resultados
if __name__=='__main__':
    C=list(itertools.product((1,2**.5,2**-.5),(1,-1),(0.,2.104),(1,.5),(.12,-.12),(1,-1),(0,),(1,2)))
    with ProcessPoolExecutor(4) as ex:
        R=sorted(ex.map(f25,C,chunksize=4),key=lambda r:abs(r[2]-.14905))
        print('MU     ',*['%+.3f'%m for m in MU]); print('articulo',*['%.3f'%e for e in EP])
        lit=[(1,1,0.,1,.12,1,0,1),(2**.5,1,0.,1,.12,1,0,1),(1,1,2.104,1,.12,1,0,1),(2**.5,1,2.104,1,.12,1,0,1)]
        for c in lit+[r[0] for r in R[:8]]:
            v=list(ex.map(g,[(c,m,.1) for m in MU]+[(c,.25,.01)]))
            print([round(float(x),3) for x in c],' '.join('%s%.3f'%('*' if z<0 else ' ',x) for z,x in v[:-1]),'| w=0.01: %.5f'%v[-1][1],flush=True)
