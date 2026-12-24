"""Pruebas de regresion: python3 test_regresion.py  (menos de 1 min)"""
import numpy as np
from zgnr_bdg import P, scf, blocks, z2, gap, finite
from codopaje import scf_sc
from ancho_sc import blocks_wide, sites
p=dict(P); mf=scf(p)
g=lambda b: gap(*b)/p['Delta']
b=blocks(p,mf,-.25); assert z2(*b)==-1 and abs(g(b)-.1113)<2e-3; print('1 ok: topologico, gap 0.111 Delta')
b=blocks(p,mf,-.5); assert z2(*b)==1; print('2 ok: trivial con ambos espines en E_F')
s=scf_sc(p,2,0.); b=blocks_wide(p,*sites(p,s,2,-.25,s['v']),0,2); assert abs(g(b)-.1113)<3e-3; print('3 ok: supercelda = celda simple')
q=dict(p,Delta=.04); e,_=finite(*blocks(q,mf,-.25),1000); e=np.sort(abs(e))/.04; assert e[0]<.01<.1<e[2]; print('4 ok: par de modos casi cero separado del resto',e[[0,2]].round(4))
q=dict(p,F=0.); m0=scf(q); assert z2(*blocks(q,m0,-.4))==1; print('5 ok: sin campo ni dopantes es trivial')
s=scf_sc(q,3,.5); b=blocks_wide(q,*sites(q,s,3,max(s['ev'])-.1,s['v']),2,3); assert z2(*b)==-1; print('6 ok: codopaje N/B sin campo es topologico')
