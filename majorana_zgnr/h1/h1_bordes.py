"""H1: bordes de banda de la cinta aislada en k=pi, y peso en la subred B (la que toca el SC), para F=+-0.12."""
from zgnr_bdg import *
for F in (.12,-.12):
    s=scf(dict(P,F=F)); H,T,y=ribbon(3,2.88)
    for nom,o in (('a',s['nd']),('b',s['nu'])):
        e,v=np.linalg.eigh(H-T-T.T+np.diag(F*y+2.88*(o-.5)-s['ef'])); print(F,nom,[(round(float(e[i]),3),round(float((v[1::2,i]**2).sum()),2)) for i in (2,3)])
