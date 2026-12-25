"""Cinta ZGNR del modelo de Ma et al. (sin dopar, F=0.12) cruzando una macla de 60 grados del SC de dos orbitales.
La macla se construye girando el cristal: hoppings traspuestos (t12 -> -t12), con lambda igual. Delta realista: 1 meV."""
import sys, time; sys.path.insert(0,'..')
from zgnr_bdg import *
# ensambla una cinta finita con el corte en la mitad; orden por celda para que la matriz sea de banda
def cinta(A,B,D,L):
    n=len(D); I,J,V=[],[],[]; Z=np.zeros((n,n))
    def pon(i,j,M):
        a,b=np.nonzero(abs(M)>1e-14); I.append(a+2*n*i); J.append(b+2*n*j); V.append(M[a,b])
    for i in range(L):
        h,T=A if i<L//2 else B
        pon(i,i,np.block([[h,D],[D.conj().T,-h.conj()]]))
        if i<L-1:
            if i==L//2-1: T=(A[1]+B[1])/2                      # enlace de la frontera: media de los dos lados
            X=np.block([[T,Z],[Z,-T.conj()]]); pon(i,i+1,X); pon(i+1,i,X.conj().T)
    return sp.csc_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),(2*n*L,2*n*L))
# uso: zgnr_macla.py [mu] [w] [L ...]; sin mu se elige el de mayor gap
if __name__=='__main__':
    a=sys.argv[1:]; Ls=[int(x) for x in a[2:]] or [6000]; P['w']=float(a[1]) if len(a)>1 else P['w']
    t0=time.time(); mf=scf(P,nk=200)
    # potencial quimico: se elige por el gap de la cinta uniforme, sin mirar la macla
    c=[]
    for mu in ([float(a[0])] if a else np.arange(-.35,.36,.05)):
        h,T,D=blocks(P,mf,mu); c.append((gap(h,T,D,nk=1201)/P['Delta'],z2(h,T,D),mu))
    print('gap/Delta, nu, mu:',[(round(g,3),v,round(m,2)) for g,v,m in c],flush=True)
    g,_,mu=max(x for x in c if x[1]==-1); h,T,D=blocks(P,mf,mu)
    P2=dict(P,t12=-P['t12']); h2,T2,D2=blocks(P2,mf,mu); print('mu=%.2f gap A %.4f B %.4f nu B %d  t=%.0fs'%(mu,g,gap(h2,T2,D2,nk=301)/P['Delta'],z2(h2,T2,D2),time.time()-t0),flush=True)
    for L in Ls:
        for nom,X in (('uniforme',(h,T)),('macla',(h2,T2))):
            M=cinta((h,T),X,D,L); e,v=sla.eigsh(M,k=8,sigma=1e-9); o=np.argsort(abs(e)); r=(abs(v[:,o])**2).reshape(L,-1,8).sum(1)
            print('L=%d %-9s |E|/Delta'%(L,nom),(abs(e[o])[::2]/P['Delta']).round(4),'peso tercio central',r[L//3:2*L//3].sum(0)[::2].round(2),'%.0fs'%(time.time()-t0),flush=True)
