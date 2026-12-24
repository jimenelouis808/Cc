"""H1: la hipotesis N/B sin campo (m=3, V=0.5 eV, F=0), depende de lo que no sabemos del SC? nu y gap con 7 filas de SC (no convergido)."""
import itertools
from concurrent.futures import ProcessPoolExecutor
from ancho_sc import *
q=dict(P,F=0.); D=(.03,.06,.1,.15)
S={V:scf_sc(q,3,V) for V in (.5,-.5,0.)}      # V<0: N y B intercambian borde respecto al SC
# evalúa una combinación
def f(a):
    V,e0,w,lam=a; r=[]; s=S[V]
    for d in D:
        b=blocks_wide(dict(q,eps2=e0+1.,w=w,lam=lam),*sites(q,s,3,max(s['ev'])-d,s['v']),2,3); r.append((z2(*b),gap(*b,nk=161,refine=3)/1e-3))
    return a,r
# cálculo e impresión de resultados
if __name__=='__main__':
    for V,s in S.items(): print('V=%+.1f m_max=%.3f gap_up=%.3f gap_dn=%.3f'%(V,abs(s['nu']-s['nd']).max(),s['gu'],s['gd']))
    print('mu = tope de banda -',D); n=t=0
    with ProcessPoolExecutor(4) as ex:
        for a,r in ex.map(f,itertools.product((.5,-.5,0.),(-1.,0.,1.104),(.1,.1*2**.5),(.2,.0784))):
            if a[0]: n+=sum(x[0]<0 for x in r); t+=len(r)
            print('V=%+.1f e0=%+.3f w=%.3f lam=%.4f'%a,*['%+d/%.3f'%x for x in r],flush=True)
    print('con dopantes: nu=-1 en',n,'de',t)
