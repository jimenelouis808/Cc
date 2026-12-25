"""Cinta FINITA sobre SC infinito, a energia cero: separacion de los Majoranas frente a la longitud, y union con macla.
La autoenergia es exacta para SC uniforme. Macla: cada lado usa la suya (t12 -> -t12) y los terminos cruzados son la media: APROXIMADO.
|E| es una cota superior: falta el factor de renormalizacion, que solo la reduce. uso: cinta_finita.py {zgnr|janus} w d"""
from longitud import *
import scipy.sparse.linalg as sla
NK=4096
def _s(a): p,k,R=a; return sigma(p,k,0.,R,4096)
# tabla S[(dr,dx)][dc]: autoenergia en espacio real; dc distancia en celdas primitivas
def tablas(p,R,ex):
    ks=2*np.pi*(np.arange(NK)+.5)/NK; Z=list(ex.map(_s,[(p,k,R) for k in ks],chunksize=64)); t={}
    for dr in range(-R+1,R):
        g=np.array([(z[0][dr] if dr>=0 else z[1][-dr]) for z in Z])
        for dx in (-.5,0.,.5): t[dr,dx]=np.fft.ifft(g*np.exp(1j*ks*dx)[:,None,None],axis=0)*np.exp(1j*np.pi*np.arange(NK)/NK)[:,None,None]
    return t
# H efectivo de L celdas (de m primitivas); mitad derecha con la tabla t2
def heff(c,L,t1,t2):
    n=len(c['on']); I=np.eye(L); up=np.eye(L,k=1); h=np.kron(I,c['H']+np.diag(c['on']))+np.kron(up,c['T'])+np.kron(up.T,c['T'].T); N=n*L
    X=np.kron(h,s0)-np.kron(np.diag(np.tile(c['mag'],L)),sx); M=np.zeros((4*N,4*N),complex); M[:2*N,:2*N]=X; M[2*N:,2*N:]=-X
    dc=(np.arange(L)[:,None]-np.arange(L)[None,:])*c['m']; der=np.arange(L)>=L//2; w2=(der[:,None]*1.+der[None,:])/2
    for a,ca,ra,xa in c['ac']:
        for b,cb,rb,xb in c['ac']:
            d=dc+ca-cb; f=lambda i: np.where(abs(d)<NK//2,1,0)
            # el gauge antiperiodico cambia el signo al dar la vuelta: indices negativos -> -t[NK+d]
            sg=np.where(d<0,-1,1); T1=t1[ra-rb,xa-xb][d%NK]*sg[...,None,None]; T2=t2[ra-rb,xa-xb][d%NK]*sg[...,None,None]; Sg=T1*(1-w2)[...,None,None]+T2*w2[...,None,None]
            ia=np.arange(L)*n+a; ib=np.arange(L)*n+b
            for u,U in enumerate((0,1,2*N,2*N+1)):
                for v,V in enumerate((0,1,2*N,2*N+1)): M[np.ix_(U+2*ia,V+2*ib)]+=Sg[:,:,u,v]
    return M,n,N
def niveles(M,n,N,L,k=6):
    assert abs(M-M.conj().T).max()<1e-9; lu=la.lu_factor(M-1e-9*np.eye(len(M))); op=sla.LinearOperator(M.shape,matvec=lambda x:la.lu_solve(lu,x),dtype=complex)
    e,v=sla.eigsh(op,k=k,which='LM'); e=1/e+1e-9; o=np.argsort(abs(e)); e=abs(e[o]); v=v[:,o]
    r=(abs(v)**2).reshape(2,L,2*n,-1).sum((0,2)); return e,r[L//3:L-L//3].sum(0)
if __name__=='__main__':
    q,w,d=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); p=dict(P,w=w,F=.12 if q=='zgnr' else 0.); c=zgnr(p) if q=='zgnr' else janus(p,4)
    c['on']=c['on0']-max(tope(c)[0])+d; R=max(a[2] for a in c['ac'])+1
    with ProcessPoolExecutor(4) as ex: t1=tablas(p,R,ex); t2=tablas(dict(p,t12=-p['t12']),R,ex)
    for l in [int(x) for x in sys.argv[4:]]:
        for nom,T in (('uniforme',t1),('macla',t2)):
            L=l//c['m']; e,z=niveles(*heff(c,L,t1,T),L); print('%s w=%.2f %4d celdas %5.0f nm %-8s |E0|/Delta'%(q,w,l,l*.246,nom),(e[::2]/p['Delta']).round(4),'centro',z[::2].round(2),flush=True)
