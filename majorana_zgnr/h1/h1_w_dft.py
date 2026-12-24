"""H1: gap del codopaje N/B sin campo con el acoplamiento w = 20 meV (Gani et al. 2019, DFT de grafeno/NbSe2) frente a w = 100 meV."""
import itertools
from concurrent.futures import ProcessPoolExecutor
from ancho_sc import *

# cinta codopada: m=3, |V|=0.5 eV, F=0; el signo de V elige que borde (N o B) queda sobre el SC
q=dict(P,F=0.); D=(.06,.1,.15); S={V:scf_sc(q,3,V) for V in (.5,-.5)}

# nu y gap (en Delta) para cada mu, con 7 filas de SC; refine=5 resuelve gaps de ~1e-3 Delta
def f(a):
    V,e0,w=a; s=S[V]; r=[]
    for d in D:
        b=blocks_wide(dict(q,eps2=e0+1.,w=w),*sites(q,s,3,max(s['ev'])-d,s['v']),2,3); r.append((z2(*b),gap(*b,nk=121,refine=5)/1e-3))
    return a,r

# cálculo e impresión de resultados
if __name__=='__main__':
    print('mu = tope de banda -',D)
    with ProcessPoolExecutor(4) as ex:
        for a,r in ex.map(f,itertools.product((.5,-.5),(-1.,0.,1.104),(.1,.02))): print('V=%+.1f e0=%+.3f w=%.2f'%a,*['%+d/%.4f'%x for x in r],flush=True)
