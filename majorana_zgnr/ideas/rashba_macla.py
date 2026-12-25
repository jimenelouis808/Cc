"""Par de la macla: separacion con Rashba y perturbaciones combinadas (R=10, L=70).
Aviso: que direccion del espin separa mas NO converge con R; solo vale la cota, menos de 0.015 Delta.
Tambien: cable a 30 grados frente a un SC sin Ising (deben ser igual de malos si el apareamiento se anula)."""
from reglas import *
B=dict(brazos=[D[3],D[0]],modo='macla',R=10,L=70,umbral=.15)
if __name__=='__main__':
    q=np.radians
    corre([('Rashba %.2f espin a %d'%(r,x),dict(B,rash=r,phi=q(x))) for r in (.05,.1,.2) for x in (0,45,90)],'Rashba')
    corre([('R=14 Rashba .10 espin a %d'%x,dict(B,R=14,rash=.1,phi=q(x))) for x in (0,90)]+[('escalon, Rashba .10 espin a %d'%x,dict(B,modo='escalon',tp=.2,rash=.1,phi=q(x))) for x in (0,90)],'comprobacion')
    corre([('desorden .3, inclinado 15, s%d'%s,dict(B,dis=.3,th=q(75),semilla=s)) for s in range(3)]+[('desorden .3, Rashba .1, espin a %d, s%d'%(x,s),dict(B,dis=.3,rash=.1,phi=q(x),semilla=s)) for x in (0,90) for s in range(3)],'combinadas')
    corre([('30 grados, lam=%.1f, L=%d'%(l,L),dict(brazos=[(-1,-1),(1,1)],lam=l,L=L,R=10,umbral=1e-3)) for l in (.3,0.) for L in (40,80)],'cable a 30 grados')
