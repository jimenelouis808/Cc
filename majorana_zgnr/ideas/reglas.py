"""Cable semimetalico sobre SC Ising: la direccion del cable y el signo del Ising como herramientas de diseno.
Modelo minimo (red triangular, un orbital, Delta exagerado). NO es un material real. Energias en unidades de Delta."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from concurrent.futures import ProcessPoolExecutor
D=[(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]                       # vecinos, uno cada 60 grados
xy=lambda a,b:(a+b/2,b*3**.5/2)                                  # coordenadas reales

# brazos: lista de direcciones (da,db) que salen del origen, L sitios cada uno
# modo: 'uniforme'; 'macla' (lam cambia de signo en x=0); 'escalon' (dos capas con lam opuesto, la de arriba solo en x<0)
def H(brazos,L=60,modo='uniforme',t=1.,mu_s=1.,lam=.3,Dl=.3,tc=1.,mu_c=-1.,w=1.,th=np.pi/2,phi=0.,rash=0.,dis=0.,semilla=0,R=10,tp=.3,corte=1.):
    ch=[(0,0)]; enl=[]
    for d in brazos:
        ult=0
        for i in range(1,L+1): ch.append((d[0]*i,d[1]*i)); enl.append((ult,len(ch)-1)); ult=len(ch)-1
    # sitios del superconductor cerca del cable; capa 0 = superior (o unica), capa 1 = inferior
    base={(a+i,b+j) for a,b in ch for i in range(-R,R+1) for j in range(-R,R+1) if abs(i+j)<=R}
    S={}
    for a,b in sorted(base):
        if modo!='escalon' or xy(a,b)[0]<0: S[a,b,0]=len(S)
        if modo=='escalon': S[a,b,1]=len(S)
    n=len(S); N=2*n+len(ch); I=[];J=[];V=[]
    def pon(i,j,v): I.append(i);J.append(j);V.append(v)
    di=[];dj=[];dv=[]
    for (a,b,c),i in S.items():
        for s in (0,1): pon(2*i+s,2*i+s,-mu_s)
        di+=[2*i,2*i+1]; dj+=[2*i+1,2*i]; dv+=[Dl,-Dl]
        if c==0 and (a,b,1) in S:                                 # salto entre capas
            j=S[a,b,1]
            for s in (0,1): pon(2*i+s,2*j+s,-tp); pon(2*j+s,2*i+s,-tp)
        for q in range(6):
            j=S.get((a+D[q][0],b+D[q][1],c))
            if j is None: continue
            xm=xy(a+D[q][0]/2,b+D[q][1]/2)[0]                     # punto medio del enlace
            l=lam*((-1 if xm>0 else 1 if xm<0 else 0) if modo=='macla' else (1-2*c) if modo=='escalon' else 1)
            for s in (0,1): pon(2*i+s,2*j+s,-t+1j*l*(1-2*s)*(-1)**q)
            if rash:                                              # Rashba i r (sx dy - sy dx)
                dx,dy=np.cos(np.pi*q/3),np.sin(np.pi*q/3)
                pon(2*i,2*j+1,1j*rash*(dy+1j*dx)); pon(2*i+1,2*j,1j*rash*(dy-1j*dx))
    # cable de un solo espin (th,phi), acoplado a la capa que queda a la vista
    f=[np.cos(th/2),np.sin(th/2)*np.exp(1j*phi)]; rng=np.random.default_rng(semilla)
    for k,(a,b) in enumerate(ch):
        i=S.get((a,b,0),S.get((a,b,1))); K=2*n+k; pon(K,K,-mu_c+dis*rng.uniform(-1,1))
        for s in (0,1): pon(2*i+s,K,w*f[s]); pon(K,2*i+s,w*np.conj(f[s]))
    for p,q in enl:
        v=-tc*(corte if p==0 else 1); pon(2*n+p,2*n+q,v); pon(2*n+q,2*n+p,v)
    h=sp.csr_matrix((V,(I,J)),(N,N),dtype=complex); d=sp.csr_matrix((dv,(di,dj)),(N,N),dtype=complex)
    return sp.bmat([[h,d],[d.conj().T,-h.conj()]]).tocsc(),N,n

# niveles mas bajos, y peso de los modos casi nulos cerca del origen (en numero de Majoranas)
def caso(a):
    nom,kw=a; kw=dict(kw); um=kw.pop('umbral',.02); M,N,n=H(**kw); assert abs(M-M.conj().T).max()<1e-12
    e,v=sla.eigsh(M,k=14,sigma=1e-7); o=np.argsort(abs(e)); e=abs(e[o])/kw.get('Dl',.3); v=v[:,o]
    r=(abs(v[:N])**2+abs(v[N:])**2)[2*n:]; r=r/r.sum(0); L=kw.get('L',60); nb=(r.shape[0]-1)//L
    cen=[0]+[1+b*L+i for b in range(nb) for i in range(L//3)]; z=e<um
    return nom,z.sum(),r[cen][:,z].sum(),e[~z][0],e[z].max() if z.any() else np.nan

def corre(J,titulo):
    print('\n##',titulo); print('%-46s %8s %8s %10s %9s'%('caso','modos~0','centro','gap/Delta','Emax~0'))
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(caso,J): print('%-46s %8d %8.2f %10.3f %9.1e'%x,flush=True)

if __name__=='__main__':
    d=D; recta=[d[3],d[0]]
    corre([('0 grados (vecinos)',dict(brazos=[d[3],d[0]])),('30 grados',dict(brazos=[(-1,-1),(1,1)])),('19 grados',dict(brazos=[(-2,-1),(2,1)])),('T de 90 grados',dict(brazos=[d[3],d[0],(-1,2)]))],'1. Direccion del cable')
    corre([('codo 60',dict(brazos=[d[3],d[1]])),('codo 120',dict(brazos=[d[3],d[2]])),('Y (0,120,240)',dict(brazos=[d[0],d[2],d[4]])),('T de 60 (180,0,60)',dict(brazos=[d[3],d[0],d[1]])),('estrella de 6',dict(brazos=d))],'2. Uniones: regla |N+ - N-|')
    corre([('macla',dict(brazos=recta,modo='macla'))]+[('escalon tp=%.1f'%x,dict(brazos=recta,modo='escalon',tp=x)) for x in (0.,.2,.5)]+[('escalon tp=0.2, enlace del cable al %d%%'%(100*c),dict(brazos=recta,modo='escalon',tp=.2,corte=c)) for c in (.5,.1)]+[('control: recta',dict(brazos=recta))],'3. Cable RECTO, el SC cambia de signo')
