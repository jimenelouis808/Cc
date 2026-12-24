"""H1: (a) valida los ajustes con la curva Eg(mu) no usada; (b) prueba el modelo TNN (terceros vecinos) de Liu, Tabla III."""
from h1_ajuste import *
c0=np.load(__import__('os').path.join(__import__('os').path.dirname(__file__),'..','datos','ma_v3_fig2d.npy')); MU=np.array([-.42,-.335,-.25,-.219,-.19,-.157,-.12,0.,.1,.17,.25,.311,.35]); EP=np.interp(MU,c0[:,0],c0[:,1]-.007)/2
SOL=[('A',(.205,.204,-.368,.985),.1),('B',(-.509,.254,.211,1.115),.1),('C',(-.237,.163,.083,.406),.1*2**.5),('Liu, F=-0.12',(.218,.338,.057,0.),.1),('Liu, F=-0.12, w*r2',(.218,.338,.057,0.),.1*2**.5),('Liu, F=-0.12, eps2',(.218,.338,.057,1.104),.1),('Liu, F=-0.12, eps2, w*r2',(.218,.338,.057,1.104),.1*2**.5)]
# nu y gap (en Delta) de un caso
def g(a):
    x,w,m=a; b=blocks(dict(P,t11=x[0],t12=x[1],t22=x[2],eps2=x[3],mu_s=0,w=w,F=-.12),MF[-.12],m); return z2(*b),gap(*b,nk=601,refine=3)/1e-3
TNN={'MoS2':(1.707,.085,.162,.073,.016,.087,.266,-.176,-.150),'WS2':(1.916,.047,.178,.016,-.003,.109,.325,-.206,-.163),'MoSe2':(1.546,.144,.117,.075,.052,.060,.272,-.172,-.150),'WSe2':(1.655,.117,.127,.015,.044,.075,.329,-.202,-.164)}
# tira con terceros vecinos (Tabla III de Liu)
def tnn(m,w,F):
    e2,a,b,c,r11,r12,u11,u12,u22=TNN[m]; co,s=-.5,3**.5/2; D=np.array([[co,s],[-s,co]]); hop=[]
    for E,R0 in ((np.array([[a,b],[-b,c]]),(1,0)),(np.array([[r11,r12],[r12,r11+2*r12/3**.5]]),(1.5,-s)),(np.array([[u11,u12],[-u12,u22]]),(2,0))):
        for q in range(3):
            M=np.linalg.matrix_power(D.T,q)@E@np.linalg.matrix_power(D,q); t=2*np.pi*q/3; R=(R0[0]*np.cos(t)-R0[1]*np.sin(t),R0[0]*np.sin(t)+R0[1]*np.cos(t)); hop+=[(R,M),((-R[0],-R[1]),M.T)]
    h,T=mats((0,0,0,0),w,F); xB=np.array([.5,0,.5])   # x de la fila j (centros B_j), misma eleccion de celda que blocks
    def H(k):
        G=Hk(h,T,k)
        for i,kk in enumerate(np.atleast_1d(k)):
            for R,M in hop:
                dj=round(R[1]/s)
                for j in range(3):
                    if 0<=j+dj<3: G[i,n+4*j:n+4*j+4,n+4*(j+dj):n+4*(j+dj)+4]+=np.kron(M,s0)*np.exp(1j*kk*round(R[0]-xB[j+dj]+xB[j]))
        return G
    return H,e2
# cálculo e impresión de resultados
if __name__=='__main__':
    print('mu      ',*['%+.3f'%m for m in MU]); print('Ma v3   ',*[' %.3f'%e for e in EP])
    with ProcessPoolExecutor(4) as ex:
        for nom,x,w in SOL:
            r=list(ex.map(g,[(x,w,m) for m in MU])); v=np.array([b for a,b in r]); print('%-26s'%nom,*['%s%.3f'%('*' if a<0 else ' ',b) for a,b in r],'| rms %.3f'%np.sqrt(((v-EP)**2).mean()),flush=True)
    print('TNN: |E| min en los 4 cierres; |E| min en los 3 kF (eV)')
    I=np.diag(R*1.)
    for m in TNN:
        for w in (.1,.1*2**.5):
            for F in (-.12,.12):
                H,e2=tnn(m,w,F); S=np.diag((~R)*(e2-1.)); G=H([0,np.pi])+S; K=H(np.array([.41,.478,.831])*np.pi)+S+.23*I
                assert abs(G-G.conj().transpose(0,2,1)).max()<1e-12
                print(m,round(w,3),F,[round(float(abs(np.linalg.eigvalsh(G-b*I)).min()),3) for b in BL],abs(np.linalg.eigvalsh(K)).min(1).round(3).tolist())
