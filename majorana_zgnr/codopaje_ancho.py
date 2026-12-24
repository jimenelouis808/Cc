"""Piloto codopaje N/B sin campo externo, con superconductor ancho."""
from ancho_sc import *
p=dict(P,F=0.)
for m,V in ((1,0.),(3,.5),(3,1.),(4,1.),(6,1.)):
    s=scf_sc(p,m,V); mg=abs(s['nu']-s['nd']).max(); r=[]
    for e in (0,2,4):
        c=[]
        for d in (.03,.06,.1,.15):
            mu=max(s['ev'])-d; b=blocks_wide(p,*sites(p,s,m,mu,s['v']),e,m); c.append('%+d/%.2f'%(z2(*b),gap(*b,nk=101,refine=2)/1e-3))
        r.append((3+2*e,c))
    print('m',m,'V',V,'gap_up %.3f gap_dn %.3f'%(s['gu'],s['gd']),*r,flush=True)
